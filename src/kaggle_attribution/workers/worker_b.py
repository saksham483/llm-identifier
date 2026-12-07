"""Worker B: Multi-proxy token-level log-likelihood (surprisal) scorer."""

from abc import ABC
from abc import abstractmethod
from collections import Counter
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

from kaggle_attribution.config import ProxyModelConfig
from kaggle_attribution.config import WorkerBConfig
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.workers.base import BaseExpertWorker
from kaggle_attribution.workers.base import MultinomialLogisticClassifier


_WORD_RE = re.compile(r"[A-Za-z0-9_']+|[^\w\s]")


def summarize_token_logprobs(
    token_logprobs: Sequence[Optional[float]],
    token_ranks: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Convert raw token log-likelihoods into a 10-D surprisal feature vector.

    Args:
        token_logprobs: Per-token log probabilities (None entries ignored).
        token_ranks: Optional greedy rank indices (0 = top-1 token).

    Returns:
        Array of shape (10,) capturing mean, dispersion, quantiles,
        burstiness, tail ratios, and rank statistics.
    """
    surprisals = np.array(
        [-float(lp) for lp in token_logprobs if lp is not None],
        dtype=np.float64,
    )
    if surprisals.size == 0:
        return np.zeros(10, dtype=np.float64)

    surprisals = np.clip(surprisals, 0.0, 25.0)
    mean_s = float(np.mean(surprisals))
    std_s = float(np.std(surprisals))
    p10, p50, p90 = [
        float(v) for v in np.percentile(surprisals, [10.0, 50.0, 90.0])
    ]

    win = 16
    if surprisals.size >= win:
        n_wins = surprisals.size // win
        chunk_means = np.mean(
            surprisals[: n_wins * win].reshape(n_wins, win), axis=1
        )
        burstiness = float(np.std(chunk_means))
    else:
        burstiness = std_s

    tail_ratio = float(np.mean(surprisals > 4.0))
    low_ratio = float(np.mean(surprisals < 0.5))

    if token_ranks:
        ranks = np.asarray(token_ranks, dtype=np.float64)
        mean_log_rank = float(np.mean(np.log1p(np.maximum(ranks, 0.0))))
        top1_rate = float(np.mean(ranks == 0.0))
    else:
        mean_log_rank = 0.0
        top1_rate = 0.0

    return np.array(
        [
            mean_s,
            std_s,
            p10,
            p50,
            p90,
            burstiness,
            tail_ratio,
            low_ratio,
            mean_log_rank,
            top1_rate,
        ],
        dtype=np.float64,
    )


class ProxyScorerBackend(ABC):
    """Abstract interface for a single likelihood proxy model."""

    requires_fold_fit: bool = False

    def clone(self) -> "ProxyScorerBackend":
        """Return a fresh backend instance for inner cross-fitting."""
        return self

    def fit(
        self,
        samples: Sequence[PassageSample],
        labels: np.ndarray,
    ) -> None:
        """Optionally fit fold-scoped surrogate proxy statistics."""
        del samples, labels

    @abstractmethod
    def score_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return (N, 10) surprisal feature matrix for passages."""


class NGramLanguageModelBackend(ProxyScorerBackend):
    """Interpolated Laplace-smoothed bigram LM proxy for fast CPU scoring."""

    requires_fold_fit = True

    def __init__(
        self,
        proxy_index: int = 0,
        smoothing: float = 0.25,
        vocab_cap: int = 4096,
    ) -> None:
        """Initialize smoothed n-gram proxy model."""
        self.proxy_index = proxy_index
        self.smoothing = smoothing
        self.vocab_cap = vocab_cap
        self._unigrams: Counter[str] = Counter()
        self._next_counts: Counter[str] = Counter()
        self._bigrams: Dict[str, Counter[str]] = defaultdict(Counter)
        self._total_tokens = 1
        self._vocab_size = 2

    def clone(self) -> "NGramLanguageModelBackend":
        """Return an unfitted copy with identical hyperparameters."""
        return NGramLanguageModelBackend(
            proxy_index=self.proxy_index,
            smoothing=self.smoothing,
            vocab_cap=self.vocab_cap,
        )

    def _tokenize(self, text: str) -> List[str]:
        tokens = [tok.lower() for tok in _WORD_RE.findall(text)]
        return ["<BOS>"] + tokens + ["<EOS>"]

    def fit(
        self,
        samples: Sequence[PassageSample],
        labels: np.ndarray,
    ) -> None:
        """Fit class-partitioned fold LM strictly on training fold samples."""
        unique_classes = sorted(np.unique(labels).tolist())
        target_cls = unique_classes[self.proxy_index % len(unique_classes)]
        subset = [
            s.text for s, y in zip(samples, labels) if int(y) == target_cls
        ]
        if not subset:
            subset = [s.text for s in samples]

        self._unigrams.clear()
        self._next_counts.clear()
        self._bigrams.clear()
        for text in subset:
            toks = self._tokenize(text)
            for idx in range(1, len(toks)):
                prev_tok = toks[idx - 1]
                cur_tok = toks[idx]
                self._unigrams[prev_tok] += 1
                self._next_counts[cur_tok] += 1
                self._bigrams[prev_tok][cur_tok] += 1

        self._total_tokens = max(sum(self._next_counts.values()), 1)
        self._vocab_size = max(
            min(len(self._next_counts) + 1, self.vocab_cap), 2
        )

    def score_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Score token log-probabilities and summarize surprisal stats."""
        rows = []
        alpha = self.smoothing
        denom_bi = alpha * self._vocab_size
        denom_uni = self._total_tokens + denom_bi
        for text in texts:
            toks = self._tokenize(text)
            logprobs: List[float] = []
            ranks: List[int] = []
            for idx in range(1, len(toks)):
                prev_tok = toks[idx - 1]
                cur_tok = toks[idx]
                prev_count = self._unigrams.get(prev_tok, 0)
                bi_counter = self._bigrams.get(prev_tok)
                cur_bi = bi_counter.get(cur_tok, 0) if bi_counter else 0
                cur_uni = self._next_counts.get(cur_tok, 0)
                p_bi = (cur_bi + alpha) / (prev_count + denom_bi)
                p_uni = (cur_uni + alpha) / denom_uni
                prob = 0.65 * p_bi + 0.35 * p_uni
                logprobs.append(math.log(max(prob, 1e-12)))
                if bi_counter:
                    higher = sum(
                        1 for cnt in bi_counter.values() if cnt > cur_bi
                    )
                    ranks.append(higher)
                else:
                    ranks.append(self._vocab_size // 2)
            rows.append(summarize_token_logprobs(logprobs, ranks))
        return np.vstack(rows)


class OpenAICompatibleLogprobsBackend(ProxyScorerBackend):
    """HTTP client calling OpenAI-compatible completions with logprobs=1."""

    def __init__(
        self,
        proxy: ProxyModelConfig,
        session: Optional[Any] = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        """Initialize HTTP logprobs proxy client."""
        if not proxy.api_url:
            raise ValueError(
                f"Proxy '{proxy.name}' requires api_url for API backend."
            )
        self.proxy = proxy
        self.session = session if session is not None else requests.Session()
        self.timeout_seconds = timeout_seconds

    def score_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Fetch token logprobs for each passage and extract features."""
        endpoint = self.proxy.api_url.rstrip("/") + "/v1/completions"
        api_key = os.environ.get(self.proxy.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        rows = []
        for text in texts:
            payload = {
                "model": self.proxy.model_id,
                "prompt": text,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 1,
            }
            resp = self.session.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            body = resp.json()
            token_lps = body["choices"][0]["logprobs"]["token_logprobs"]
            rows.append(summarize_token_logprobs(token_lps))
        return np.vstack(rows)


class HuggingFaceCausalLMBackend(ProxyScorerBackend):
    """Local Kaggle GPU causal-LM token log-likelihood and rank scorer."""

    def __init__(
        self,
        model_id: str,
        batch_size: int = 8,
        max_length: int = 512,
        device: Optional[str] = None,
    ) -> None:
        """Initialize Hugging Face causal LM scorer lazily."""
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> Tuple[Any, Any, Any]:
        import torch
        from transformers import AutoModelForCausalLM
        from transformers import AutoTokenizer

        if self._model is None or self._tokenizer is None:
            dev = self.device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            dtype = torch.float16 if dev == "cuda" else torch.float32
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=dtype
            ).to(dev)
            self._model.eval()
        return torch, self._tokenizer, self._model

    def score_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Compute exact shifted token logprobs and ranks in GPU batches."""
        torch, tok, model = self._ensure_loaded()
        dev = next(model.parameters()).device
        rows: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = list(texts[start:start + self.batch_size])
                enc = tok(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                ).to(dev)
                outputs = model(**enc)
                shift_logits = outputs.logits[:, :-1, :]
                shift_labels = enc["input_ids"][:, 1:]
                shift_mask = enc["attention_mask"][:, 1:]
                log_probs = torch.log_softmax(shift_logits, dim=-1)
                tok_lps = torch.gather(
                    log_probs, 2, shift_labels.unsqueeze(-1)
                ).squeeze(-1)
                tok_logits = torch.gather(
                    shift_logits, 2, shift_labels.unsqueeze(-1)
                )
                tok_ranks = (shift_logits > tok_logits).sum(dim=-1)

                for i in range(len(batch_texts)):
                    valid = shift_mask[i].bool()
                    lps = tok_lps[i][valid].detach().cpu().tolist()
                    rnks = tok_ranks[i][valid].detach().cpu().tolist()
                    rows.append(summarize_token_logprobs(lps, rnks))
        return np.vstack(rows)


class LikelihoodProxyWorker(BaseExpertWorker):
    """Worker B: Aggregates surprisal across multiple open-weight proxies."""

    worker_name = "worker_b"

    def __init__(
        self,
        config: WorkerBConfig,
        num_classes: int,
        scorers: Optional[Sequence[ProxyScorerBackend]] = None,
    ) -> None:
        """Initialize Worker B with proxy configurations or custom scorers."""
        super().__init__(num_classes=num_classes)
        self.config = config
        self._custom_scorers = list(scorers) if scorers is not None else None

    def _build_scorers(self) -> List[ProxyScorerBackend]:
        if self._custom_scorers is not None:
            return [sc.clone() for sc in self._custom_scorers]

        scorers: List[ProxyScorerBackend] = []
        for idx, proxy in enumerate(self.config.proxy_models):
            if self.config.backend == "ngram":
                scorers.append(NGramLanguageModelBackend(proxy_index=idx))
            elif self.config.backend == "api":
                scorers.append(
                    OpenAICompatibleLogprobsBackend(
                        proxy=proxy,
                        timeout_seconds=self.config.timeout_seconds,
                    )
                )
            elif self.config.backend == "huggingface":
                scorers.append(
                    HuggingFaceCausalLMBackend(
                        model_id=proxy.model_id,
                        batch_size=self.config.batch_size,
                        max_length=self.config.max_length,
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported Worker B backend '{self.config.backend}'."
                )
        return scorers

    def _score_all_proxies(
        self, scorers: Sequence[ProxyScorerBackend], texts: Sequence[str]
    ) -> np.ndarray:
        if len(scorers) == 1:
            mats = [scorers[0].score_texts(texts)]
        else:
            with ThreadPoolExecutor(max_workers=len(scorers)) as pool:
                mats = list(pool.map(lambda sc: sc.score_texts(texts), scorers))

        base = np.hstack(mats)
        if len(mats) < 2:
            return base
        deltas = []
        for i in range(len(mats)):
            for j in range(i + 1, len(mats)):
                deltas.append((mats[i][:, 0] - mats[j][:, 0])[:, None])
        return np.hstack([base] + deltas)

    def _score_train_features(
        self,
        scorers: Sequence[ProxyScorerBackend],
        train_samples: Sequence[PassageSample],
        train_labels: np.ndarray,
    ) -> np.ndarray:
        """Compute leak-free training surprisal features via inner 2-fold."""
        if not any(sc.requires_fold_fit for sc in scorers) or len(
            train_samples
        ) < 4:
            return self._score_all_proxies(
                scorers, [s.text for s in train_samples]
            )

        n_tr = len(train_samples)
        half = n_tr // 2
        split_masks = [
            (np.arange(n_tr) >= half, np.arange(n_tr) < half),
            (np.arange(n_tr) < half, np.arange(n_tr) >= half),
        ]
        x_tr: Optional[np.ndarray] = None
        for fit_mask, score_mask in split_masks:
            sub_fit = [s for s, keep in zip(train_samples, fit_mask) if keep]
            sub_lbl = train_labels[fit_mask]
            sub_score = [
                s.text for s, keep in zip(train_samples, score_mask) if keep
            ]
            inner_scorers = [sc.clone() for sc in scorers]
            for sc in inner_scorers:
                sc.fit(sub_fit, sub_lbl)
            scored = self._score_all_proxies(inner_scorers, sub_score)
            if x_tr is None:
                x_tr = np.zeros((n_tr, scored.shape[1]), dtype=np.float64)
            x_tr[score_mask] = scored
        assert x_tr is not None
        return x_tr

    def _fit_and_predict_fold(
        self,
        train_samples: Sequence[PassageSample],
        train_labels: np.ndarray,
        val_samples: Sequence[PassageSample],
        test_samples: Optional[Sequence[PassageSample]],
        fold_idx: int,
    ) -> Tuple[
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        del fold_idx
        scorers = self._build_scorers()
        x_tr = self._score_train_features(scorers, train_samples, train_labels)

        for scorer in scorers:
            scorer.fit(train_samples, train_labels)
        x_va = self._score_all_proxies(scorers, [s.text for s in val_samples])

        clf = MultinomialLogisticClassifier(
            num_classes=self.num_classes, l2_reg=self.config.l2_reg
        )
        clf.fit(x_tr, train_labels)
        val_logits = clf.predict_logits(x_va)

        tst_logits = None
        x_te = None
        if test_samples:
            x_te = self._score_all_proxies(
                scorers, [s.text for s in test_samples]
            )
            tst_logits = clf.predict_logits(x_te)
        return val_logits, tst_logits, x_va, x_te
