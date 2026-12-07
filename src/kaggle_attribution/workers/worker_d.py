"""Worker D: Selective intra-lab sibling pairwise tie-breaker specialists."""

import math
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

from kaggle_attribution.config import SiblingPairConfig
from kaggle_attribution.config import WorkerDConfig
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import WorkerDOutput
from kaggle_attribution.workers.base import MultinomialLogisticClassifier


_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_SENT_RE = re.compile(r"[.!?]+")


class SiblingContrastExtractor:
    """Extracts microscopic formatting and phrase cues for sibling pairs."""

    def __init__(self, hash_dim: int = 512) -> None:
        """Initialize pairwise contrast extractor."""
        self.hash_dim = hash_dim

    def extract_micro_stats(self, text: str) -> np.ndarray:
        """Compute 10 fine-grained punctuation and layout contrast signals."""
        n_chars = float(max(len(text), 1))
        lines = text.splitlines() or [text]
        n_lines = float(len(lines))
        sentences = [s.strip() for s in _SENT_RE.split(text) if s.strip()]
        sent_lens = np.array(
            [len(s.split()) for s in sentences] or [0], dtype=np.float64
        )
        return np.array(
            [
                text.count("- ") / n_lines,
                text.count("* ") / n_lines,
                text.count("###") / n_lines,
                text.count("**") / n_lines,
                text.count(";") / n_chars * 100.0,
                text.count(":") / n_chars * 100.0,
                (text.count("—") + text.count("--")) / n_chars * 100.0,
                text.count("(") / n_chars * 100.0,
                float(np.mean(sent_lens)),
                float(np.std(sent_lens)),
            ],
            dtype=np.float64,
        )

    def extract_hashed_cues(self, text: str) -> np.ndarray:
        """Hash character trigrams and word bigrams into normalized vector."""
        vec = np.zeros(self.hash_dim, dtype=np.float64)
        padded = f"^{text}$"
        for idx in range(max(len(padded) - 2, 0)):
            gram = padded[idx:idx + 3].encode("utf-8")
            vec[zlib.crc32(gram) % self.hash_dim] += 1.0

        words = [w.lower() for w in _WORD_RE.findall(text)]
        for idx in range(max(len(words) - 1, 0)):
            bigram = f"{words[idx]}_{words[idx + 1]}".encode("utf-8")
            vec[zlib.crc32(bigram) % self.hash_dim] += 2.0

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def transform_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Vectorize a batch of passages for pairwise discrimination."""
        rows = [
            np.concatenate(
                [self.extract_micro_stats(t), self.extract_hashed_cues(t)]
            )
            for t in texts
        ]
        return np.vstack(rows)


def compute_sibling_activation_mask(
    primary_probs: np.ndarray,
    idx_a: int,
    idx_b: int,
    pair_cfg: SiblingPairConfig,
) -> np.ndarray:
    """Identify rows where primary workers are uncertain between siblings.

    Activates strictly when {idx_a, idx_b} dominate top-2 predictions (or carry
    >= 0.45 combined probability mass) AND margin/entropy indicate uncertainty.
    """
    probs = np.asarray(primary_probs, dtype=np.float64)
    n_rows = probs.shape[0]
    mask = np.zeros(n_rows, dtype=bool)
    top2 = np.argsort(probs, axis=1)[:, -2:]
    pair_set = {idx_a, idx_b}

    for row in range(n_rows):
        p_a = float(probs[row, idx_a])
        p_b = float(probs[row, idx_b])
        total = p_a + p_b
        is_top2 = set(top2[row].tolist()) == pair_set
        if not (is_top2 or total >= 0.45):
            continue

        margin = abs(p_a - p_b)
        q_a = min(max(p_a / max(total, 1e-12), 1e-12), 1.0 - 1e-12)
        q_b = 1.0 - q_a
        pair_ent = -(
            q_a * math.log(q_a) + q_b * math.log(q_b)
        ) / math.log(2.0)
        if (
            margin <= pair_cfg.margin_threshold
            or pair_ent >= pair_cfg.entropy_threshold
        ):
            mask[row] = True
    return mask


class IntraLabSpecialistWorker:
    """Worker D: Fold-isolated pairwise classifiers for sibling tie-breaking."""

    def __init__(
        self,
        config: WorkerDConfig,
        sibling_pairs: Sequence[SiblingPairConfig],
        label_to_index: Dict[str, int],
    ) -> None:
        """Initialize Worker D with configured sibling pairs and label map."""
        self.config = config
        self.sibling_pairs = list(sibling_pairs)
        self.label_to_index = dict(label_to_index)
        self.num_classes = len(label_to_index)
        self.extractor = SiblingContrastExtractor()

    def _fit_fold_classifier(
        self,
        train_samples: Sequence[PassageSample],
        train_mask: np.ndarray,
        idx_a: int,
        idx_b: int,
    ) -> Optional[MultinomialLogisticClassifier]:
        pair_texts: List[str] = []
        pair_targets: List[int] = []
        for idx, sample in enumerate(train_samples):
            if not train_mask[idx] or sample.label is None:
                continue
            lbl = int(sample.label)
            if lbl == idx_a:
                pair_texts.append(sample.text)
                pair_targets.append(1)  # P(label_a | {a, b})
            elif lbl == idx_b:
                pair_texts.append(sample.text)
                pair_targets.append(0)

        if (
            len(pair_texts) < self.config.min_pair_samples
            or len(set(pair_targets)) < 2
        ):
            return None

        x_pair = self.extractor.transform_batch(pair_texts)
        clf = MultinomialLogisticClassifier(
            num_classes=2, l2_reg=self.config.l2_reg, dense_dims=10
        )
        clf.fit(x_pair, np.asarray(pair_targets, dtype=np.int64))
        return clf

    @staticmethod
    def _prob_to_logit_delta(prob_a: float) -> float:
        p = min(max(prob_a, 1e-4), 1.0 - 1e-4)
        return float(np.clip(0.5 * math.log(p / (1.0 - p)), -3.0, 3.0))

    def _run_pair(
        self,
        pair_cfg: SiblingPairConfig,
        train_samples: Sequence[PassageSample],
        folds: np.ndarray,
        primary_oof_probs: np.ndarray,
        test_samples: Optional[Sequence[PassageSample]],
        primary_test_probs: Optional[np.ndarray],
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        idx_a = self.label_to_index[pair_cfg.label_a]
        idx_b = self.label_to_index[pair_cfg.label_b]
        n_train = len(train_samples)

        oof_act = compute_sibling_activation_mask(
            primary_oof_probs, idx_a, idx_b, pair_cfg
        )
        oof_prob = np.full(n_train, 0.5, dtype=np.float64)
        valid_folds: set[int] = set()

        test_act: Optional[np.ndarray] = None
        test_prob_sum: Optional[np.ndarray] = None
        if test_samples is not None and primary_test_probs is not None:
            test_act = compute_sibling_activation_mask(
                primary_test_probs, idx_a, idx_b, pair_cfg
            )
            test_prob_sum = np.zeros(len(test_samples), dtype=np.float64)

        for fold_idx in sorted(np.unique(folds).tolist()):
            clf = self._fit_fold_classifier(
                train_samples, folds != fold_idx, idx_a, idx_b
            )
            if clf is None:
                continue
            valid_folds.add(int(fold_idx))

            val_rows = np.where((folds == fold_idx) & oof_act)[0]
            if val_rows.size > 0:
                x_va = self.extractor.transform_batch(
                    [train_samples[r].text for r in val_rows]
                )
                oof_prob[val_rows] = clf.predict_proba(x_va)[:, 1]

            if test_samples is not None and test_act is not None:
                te_rows = np.where(test_act)[0]
                if te_rows.size > 0 and test_prob_sum is not None:
                    x_te = self.extractor.transform_batch(
                        [test_samples[r].text for r in te_rows]
                    )
                    test_prob_sum[te_rows] += clf.predict_proba(x_te)[:, 1]

        self._mask_untrained_folds(folds, valid_folds, oof_act, oof_prob)
        test_prob = self._finalize_test_pair(
            test_samples, test_act, test_prob_sum, len(valid_folds)
        )
        return oof_prob, oof_act, test_prob, test_act

    @staticmethod
    def _mask_untrained_folds(
        folds: np.ndarray,
        valid_folds: set[int],
        oof_act: np.ndarray,
        oof_prob: np.ndarray,
    ) -> None:
        if not valid_folds:
            oof_act[:] = False
            return
        for idx, fold_val in enumerate(folds):
            if int(fold_val) not in valid_folds:
                oof_act[idx] = False
                oof_prob[idx] = 0.5

    @staticmethod
    def _finalize_test_pair(
        test_samples: Optional[Sequence[PassageSample]],
        test_act: Optional[np.ndarray],
        test_prob_sum: Optional[np.ndarray],
        model_count: int,
    ) -> Optional[np.ndarray]:
        if test_samples is None or test_act is None:
            return None
        test_prob = np.full(len(test_samples), 0.5, dtype=np.float64)
        if model_count > 0 and test_prob_sum is not None:
            te_rows = np.where(test_act)[0]
            test_prob[te_rows] = test_prob_sum[te_rows] / float(model_count)
        else:
            test_act[:] = False
        return test_prob

    def _build_logit_adjustments(
        self,
        n_rows: int,
        pair_probs: np.ndarray,
        act_mask: np.ndarray,
    ) -> np.ndarray:
        adj = np.zeros((n_rows, self.num_classes), dtype=np.float64)
        for p_idx, pair_cfg in enumerate(self.sibling_pairs):
            idx_a = self.label_to_index[pair_cfg.label_a]
            idx_b = self.label_to_index[pair_cfg.label_b]
            for row in np.where(act_mask[:, p_idx])[0]:
                delta = self._prob_to_logit_delta(float(pair_probs[row, p_idx]))
                adj[row, idx_a] += delta
                adj[row, idx_b] -= delta
        return adj

    def fit_and_predict_oof(
        self,
        train_samples: Sequence[PassageSample],
        fold_assignments: np.ndarray,
        primary_oof_probs: np.ndarray,
        test_samples: Optional[Sequence[PassageSample]] = None,
        primary_test_probs: Optional[np.ndarray] = None,
    ) -> Tuple[WorkerDOutput, Optional[WorkerDOutput]]:
        """Train fold-isolated sibling tie-breakers and score uncertain rows."""
        t0 = time.monotonic()
        n_train = len(train_samples)
        n_pairs = len(self.sibling_pairs)
        train_ids = [s.sample_id for s in train_samples]
        pair_names = [
            f"{p.label_a}__vs__{p.label_b}" for p in self.sibling_pairs
        ]

        if not self.config.enabled or n_pairs == 0:
            elapsed = time.monotonic() - t0
            oof_empty = WorkerDOutput(
                sample_ids=train_ids,
                pair_names=pair_names,
                pair_probabilities=np.zeros(
                    (n_train, n_pairs), dtype=np.float64
                ),
                activation_mask=np.zeros((n_train, n_pairs), dtype=bool),
                logit_adjustments=np.zeros(
                    (n_train, self.num_classes), dtype=np.float64
                ),
                elapsed_seconds=elapsed,
            )
            test_empty: Optional[WorkerDOutput] = None
            if test_samples is not None:
                n_test = len(test_samples)
                test_empty = WorkerDOutput(
                    sample_ids=[s.sample_id for s in test_samples],
                    pair_names=pair_names,
                    pair_probabilities=np.zeros(
                        (n_test, n_pairs), dtype=np.float64
                    ),
                    activation_mask=np.zeros((n_test, n_pairs), dtype=bool),
                    logit_adjustments=np.zeros(
                        (n_test, self.num_classes), dtype=np.float64
                    ),
                    elapsed_seconds=elapsed,
                )
            return oof_empty, test_empty

        folds = np.asarray(fold_assignments, dtype=np.int64)
        oof_probs = np.full((n_train, n_pairs), 0.5, dtype=np.float64)
        oof_mask = np.zeros((n_train, n_pairs), dtype=bool)
        te_probs = (
            np.full((len(test_samples), n_pairs), 0.5, dtype=np.float64)
            if test_samples is not None
            else None
        )
        te_mask = (
            np.zeros((len(test_samples), n_pairs), dtype=bool)
            if test_samples is not None
            else None
        )

        for p_idx, pair_cfg in enumerate(self.sibling_pairs):
            op, oa, tp, ta = self._run_pair(
                pair_cfg,
                train_samples,
                folds,
                primary_oof_probs,
                test_samples,
                primary_test_probs,
            )
            oof_probs[:, p_idx] = op
            oof_mask[:, p_idx] = oa
            if te_probs is not None and tp is not None and ta is not None:
                assert te_mask is not None
                te_probs[:, p_idx] = tp
                te_mask[:, p_idx] = ta

        elapsed = time.monotonic() - t0
        oof_adj = self._build_logit_adjustments(n_train, oof_probs, oof_mask)
        oof_out = WorkerDOutput(
            sample_ids=train_ids,
            pair_names=pair_names,
            pair_probabilities=oof_probs,
            activation_mask=oof_mask,
            logit_adjustments=oof_adj,
            elapsed_seconds=elapsed,
        )

        test_out: Optional[WorkerDOutput] = None
        if (
            test_samples is not None
            and te_probs is not None
            and te_mask is not None
        ):
            te_adj = self._build_logit_adjustments(
                len(test_samples), te_probs, te_mask
            )
            test_out = WorkerDOutput(
                sample_ids=[s.sample_id for s in test_samples],
                pair_names=pair_names,
                pair_probabilities=te_probs,
                activation_mask=te_mask,
                logit_adjustments=te_adj,
                elapsed_seconds=elapsed,
            )
        return oof_out, test_out
