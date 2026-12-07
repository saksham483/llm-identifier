"""Level-2 passage metadata injection and worker disagreement features."""

from dataclasses import dataclass
import math
import re
from typing import List, Sequence

import numpy as np

from kaggle_attribution.contracts import jensen_shannon_divergence
from kaggle_attribution.contracts import Level1Bundle
from kaggle_attribution.contracts import margin_top2
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import shannon_entropy


_WORD_RE = re.compile(r"\S+")
_PUNCT_RE = re.compile(r"[^\w\s]")
_CODE_RE = re.compile(
    r"(?:```|`[^`]+`|\bdef\s+\w+\(|\bclass\s+\w+|\breturn\b|[{};])"
)
_MD_RE = re.compile(r"(?m)^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)")


@dataclass
class MetaFeatureMatrix:
    """Stacked Level-2 feature tensors and routing signals.

    Attributes:
        features: Full stacked Level-2 design matrix (N, D_full).
        worker_probs_stack: Primary worker probabilities (N, W, C).
        worker_logits_stack: Primary worker logits (N, W, C).
        worker_d_adjustments: Additive sibling tie-break logits (N, C).
        passage_metadata: Passage metadata matrix (N, 9).
        worker_entropies: Per-worker normalized entropies (N, W).
        context_features: Compact context matrix (metadata + entropies + JSD).
        worker_names: Ordered primary worker names matching W axis.
    """

    features: np.ndarray
    worker_probs_stack: np.ndarray
    worker_logits_stack: np.ndarray
    worker_d_adjustments: np.ndarray
    passage_metadata: np.ndarray
    worker_entropies: np.ndarray
    context_features: np.ndarray
    worker_names: List[str]


def extract_passage_metadata(
    samples: Sequence[PassageSample],
    short_code_word_threshold: int = 80,
) -> np.ndarray:
    """Compute 9 structural/lexical metadata features per passage.

    Columns:
        0: log1p(word_count)
        1: log1p(char_count)
        2: avg_word_length
        3: punctuation_density
        4: uppercase_ratio
        5: digit_ratio
        6: code_cue_density
        7: short_code_flag (1.0 if word_count <= threshold and code cues > 0)
        8: markdown_line_ratio
    """
    rows: List[List[float]] = []
    for sample in samples:
        text = sample.text
        words = _WORD_RE.findall(text)
        n_words = len(words)
        n_chars = max(len(text), 1)
        avg_wlen = (
            float(sum(len(w) for w in words)) / float(max(n_words, 1))
        )
        punct = len(_PUNCT_RE.findall(text)) / float(n_chars)
        upper = sum(1 for ch in text if ch.isupper()) / float(n_chars)
        digits = sum(1 for ch in text if ch.isdigit()) / float(n_chars)
        code_hits = len(_CODE_RE.findall(text))
        code_density = code_hits / float(max(n_words, 1))
        short_code = (
            1.0
            if (n_words <= short_code_word_threshold and code_hits > 0)
            else 0.0
        )
        n_lines = max(len(text.splitlines()), 1)
        md_ratio = len(_MD_RE.findall(text)) / float(n_lines)
        rows.append(
            [
                math.log1p(n_words),
                math.log1p(n_chars),
                avg_wlen,
                punct,
                upper,
                digits,
                code_density,
                short_code,
                md_ratio,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class MetaFeatureBuilder:
    """Combines Level-1 worker outputs, Worker D, metadata, and entropy."""

    def __init__(
        self,
        num_classes: int,
        short_code_word_threshold: int = 80,
        high_entropy_threshold: float = 0.85,
    ) -> None:
        """Initialize Level-2 meta-feature builder."""
        self.num_classes = num_classes
        self.short_code_word_threshold = short_code_word_threshold
        self.high_entropy_threshold = high_entropy_threshold

    def build(
        self,
        samples: Sequence[PassageSample],
        bundle: Level1Bundle,
    ) -> MetaFeatureMatrix:
        """Construct stacked Level-2 design matrix and routing tensors."""
        worker_names = sorted(bundle.worker_outputs.keys())
        n_rows = len(samples)
        probs_list = [
            bundle.worker_outputs[k].probabilities for k in worker_names
        ]
        logits_list = [bundle.worker_outputs[k].logits for k in worker_names]

        probs_stack = np.stack(probs_list, axis=1)  # (N, W, C)
        logits_stack = np.stack(logits_list, axis=1)  # (N, W, C)

        entropies = np.column_stack(
            [shannon_entropy(p, normalize=True) for p in probs_list]
        )
        mean_probs = np.mean(probs_stack, axis=1)
        ens_entropy = shannon_entropy(mean_probs, normalize=True)[:, None]
        ens_margin = margin_top2(mean_probs)[:, None]
        jsd = jensen_shannon_divergence(probs_list)[:, None]

        metadata = extract_passage_metadata(
            samples, short_code_word_threshold=self.short_code_word_threshold
        )

        # Dynamic context routing indicators (e.g., short code + noisy tone)
        if "worker_c" in worker_names:
            c_idx = worker_names.index("worker_c")
            high_c_ent = (
                entropies[:, c_idx] >= self.high_entropy_threshold
            ).astype(np.float64)[:, None]
        else:
            high_c_ent = np.zeros((n_rows, 1), dtype=np.float64)

        short_code_flag = metadata[:, 7:8]
        route_to_a = short_code_flag * np.maximum(high_c_ent, 0.5)

        if "worker_a" in worker_names:
            a_idx = worker_names.index("worker_a")
            routed_a_probs = route_to_a * probs_stack[:, a_idx, :]
        else:
            routed_a_probs = np.zeros(
                (n_rows, self.num_classes), dtype=np.float64
            )

        # Confidence-weighted logits per worker
        conf_weighted = (
            (1.0 - entropies[:, :, None]) * logits_stack
        ).reshape(n_rows, -1)

        blocks: List[np.ndarray] = [
            logits_stack.reshape(n_rows, -1),
            probs_stack.reshape(n_rows, -1),
            conf_weighted,
            routed_a_probs,
            metadata,
            entropies,
            ens_entropy,
            ens_margin,
            jsd,
            high_c_ent,
        ]

        if bundle.worker_d_output is not None:
            wd = bundle.worker_d_output
            wd_adj = wd.logit_adjustments
            if wd.pair_probabilities.shape[1] > 0:
                blocks.append(wd.pair_probabilities)
                blocks.append(wd.activation_mask.astype(np.float64))
            blocks.append(wd_adj)
        else:
            wd_adj = np.zeros((n_rows, self.num_classes), dtype=np.float64)

        context = np.hstack(
            [metadata, entropies, ens_entropy, ens_margin, jsd, high_c_ent]
        )
        full_features = np.hstack(blocks)
        return MetaFeatureMatrix(
            features=full_features,
            worker_probs_stack=probs_stack,
            worker_logits_stack=logits_stack,
            worker_d_adjustments=wd_adj,
            passage_metadata=metadata,
            worker_entropies=entropies,
            context_features=context,
            worker_names=worker_names,
        )
