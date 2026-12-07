"""Worker C: Contrastive discourse and AI-tone semantic transformer."""

import re
from typing import Any, List, Optional, Sequence, Tuple
import zlib

import numpy as np

from kaggle_attribution.config import WorkerCConfig
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.workers.base import BaseExpertWorker
from kaggle_attribution.workers.base import MultinomialLogisticClassifier


_ACCOMMODATING_RE = re.compile(
    r"(?i)\b(?:"
    r"certainly|happy to help|glad to help|feel free to|"
    r"let me know if|here(?:'s| is) a (?:breakdown|summary|guide)|"
    r"it(?:'s| is) important to note|worth noting|keep in mind|"
    r"on the other hand|hope this helps"
    r")\b"
)
_TRANSITION_RE = re.compile(
    r"(?i)\b(?:"
    r"furthermore|moreover|additionally|consequently|"
    r"nevertheless|comprehensive|nuanced|leverage|tapestry|"
    r"landscape|delve|facilitate|robust|paradigm|in conclusion|"
    r"to summarize|in summary|ultimately"
    r")\b"
)
_CASUAL_HUMAN_RE = re.compile(
    r"(?i)\b(?:"
    r"honestly|kinda|sorta|gonna|wanna|tbh|idk|lol|yeah|nah|"
    r"btw|imo|literally|pretty much|i guess|i think"
    r")\b"
)
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


class DiscourseFeatureExtractor:
    """Extracts AI-tone markers, transition patterns, and semantic n-grams."""

    def __init__(self, vocab_dim: int = 1024) -> None:
        """Initialize extractor with hashed word-bigram dimensionality."""
        self.vocab_dim = vocab_dim

    def extract_tone_markers(self, text: str) -> np.ndarray:
        """Compute 6 normalized discourse and tone marker signals."""
        words = _WORD_RE.findall(text)
        n_words = float(max(len(words), 1))
        accom = len(_ACCOMMODATING_RE.findall(text)) / n_words * 100.0
        trans = len(_TRANSITION_RE.findall(text)) / n_words * 100.0
        casual = len(_CASUAL_HUMAN_RE.findall(text)) / n_words * 100.0

        lower_words = [w.lower() for w in words]
        ttr = float(len(set(lower_words))) / n_words
        polite_exclaim = float(text.count("!")) / float(max(len(text), 1)) * 100
        first_person = sum(
            1 for w in lower_words if w in {"i", "me", "my", "mine"}
        ) / n_words
        return np.array(
            [
                np.log1p(accom),
                np.log1p(trans),
                np.log1p(casual),
                ttr,
                np.log1p(polite_exclaim),
                first_person,
            ],
            dtype=np.float64,
        )

    def extract_semantic_ngrams(self, text: str) -> np.ndarray:
        """Hash lexical unigrams and bigrams into a normalized vector."""
        vec = np.zeros(self.vocab_dim, dtype=np.float64)
        words = [w.lower() for w in _WORD_RE.findall(text)]
        for idx, word in enumerate(words):
            bucket = zlib.crc32(word.encode("utf-8")) % self.vocab_dim
            vec[bucket] += 1.0
            if idx + 1 < len(words):
                bi = f"{word}_{words[idx + 1]}".encode("utf-8")
                bi_bucket = zlib.crc32(bi) % self.vocab_dim
                vec[bi_bucket] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def transform_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Transform passages into dense discourse + semantic vectors."""
        rows = [
            np.concatenate(
                [self.extract_tone_markers(t), self.extract_semantic_ngrams(t)]
            )
            for t in texts
        ]
        return np.vstack(rows)


class ContrastiveToneHead:
    """Combines L2 multinomial logits with contrastive prototype cosine sims."""

    def __init__(
        self,
        num_classes: int,
        l2_reg: float = 1.0,
        contrastive_weight: float = 0.25,
        dense_dims: Optional[int] = None,
    ) -> None:
        """Initialize contrastive semantic classification head."""
        self.num_classes = num_classes
        self.contrastive_weight = contrastive_weight
        self.dense_dims = dense_dims
        self.logistic = MultinomialLogisticClassifier(
            num_classes=num_classes, l2_reg=l2_reg, dense_dims=dense_dims
        )
        self._centroids: Optional[np.ndarray] = None
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_scale: Optional[np.ndarray] = None

    def _transform_unit(self, x: np.ndarray) -> np.ndarray:
        assert self._feat_mean is not None and self._feat_scale is not None
        scaled = (x - self._feat_mean) / self._feat_scale
        norms = np.maximum(np.linalg.norm(scaled, axis=1, keepdims=True), 1e-9)
        return scaled / norms

    def fit(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Fit logistic classifier and normalized class centroids."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        self.logistic.fit(x, y)

        n_features = x.shape[1]
        mean = np.zeros(n_features, dtype=np.float64)
        scale = np.ones(n_features, dtype=np.float64)
        d_lim = n_features if self.dense_dims is None else min(
            self.dense_dims, n_features
        )
        if d_lim > 0:
            mean[:d_lim] = np.mean(x[:, :d_lim], axis=0)
            std = np.std(x[:, :d_lim], axis=0)
            scale[:d_lim] = np.where(std > 1e-8, std, 1.0)
        self._feat_mean = mean
        self._feat_scale = scale
        unit = self._transform_unit(x)

        centroids = np.zeros((self.num_classes, x.shape[1]), dtype=np.float64)
        for cls_idx in range(self.num_classes):
            mask = y == cls_idx
            if np.any(mask):
                proto = np.mean(unit[mask], axis=0)
                pnorm = max(float(np.linalg.norm(proto)), 1e-9)
                centroids[cls_idx] = proto / pnorm
        self._centroids = centroids

    def predict_logits_and_sims(
        self, features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return disentangled combined logits and prototype cosine sims."""
        if (
            self._centroids is None
            or self._feat_mean is None
            or self._feat_scale is None
        ):
            raise RuntimeError("ContrastiveToneHead must be fitted first.")
        x = np.asarray(features, dtype=np.float64)
        base_logits = self.logistic.predict_logits(x)

        unit = self._transform_unit(x)
        sims = unit @ self._centroids.T
        combined = base_logits + self.contrastive_weight * 4.0 * sims
        return combined, sims


class DeBERTaLoraBackend:
    """Kaggle GPU DeBERTa-v3 + LoRA encoder with SupCon contrastive loss."""

    def __init__(self, config: WorkerCConfig, num_classes: int) -> None:
        """Initialize DeBERTa + LoRA backend configuration."""
        self.config = config
        self.num_classes = num_classes
        self._tokenizer: Any = None
        self._base_model: Any = None

    def _load_encoder(self) -> Tuple[Any, Any, Any, Any]:
        import torch
        from transformers import AutoModel
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.config.model_name)
        model = AutoModel.from_pretrained(self.config.model_name)
        if self.config.use_lora:
            from peft import get_peft_model
            from peft import LoraConfig
            from peft import TaskType

            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=0.05,
                target_modules=["query_proj", "value_proj"],
            )
            model = get_peft_model(model, lora_cfg)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(dev)
        return torch, tok, model, dev

    @staticmethod
    def _mean_pool(last_hidden: Any, attention_mask: Any) -> Any:
        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    @staticmethod
    def _supcon_loss(torch: Any, emb: Any, labels: Any) -> Any:
        norm_emb = torch.nn.functional.normalize(emb, dim=-1)
        sim = (norm_emb @ norm_emb.T) / 0.1
        eye = torch.eye(emb.shape[0], device=emb.device)
        same_label = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        pos_mask = same_label * (1.0 - eye)
        logits_mask = 1.0 - eye
        exp_sim = torch.exp(sim - sim.max(dim=1, keepdim=True).values)
        denom = (exp_sim * logits_mask).sum(dim=1, keepdim=True) + 1e-9
        log_prob = sim - sim.max(dim=1, keepdim=True).values - torch.log(denom)
        pos_counts = pos_mask.sum(dim=1).clamp(min=1.0)
        return -((pos_mask * log_prob).sum(dim=1) / pos_counts).mean()

    def _encode_frozen(
        self,
        torch: Any,
        tok: Any,
        model: Any,
        dev: Any,
        texts: Sequence[str],
    ) -> np.ndarray:
        model.eval()
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.config.batch_size):
                batch = list(texts[start:start + self.config.batch_size])
                enc = tok(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                ).to(dev)
                out = model(**enc)
                pooled = self._mean_pool(
                    out.last_hidden_state, enc["attention_mask"]
                )
                chunks.append(pooled.detach().cpu().numpy())
        return np.vstack(chunks)

    def _finetune_and_encode(
        self,
        torch: Any,
        tok: Any,
        model: Any,
        dev: Any,
        train_texts: Sequence[str],
        train_labels: np.ndarray,
        val_texts: Sequence[str],
        test_texts: Optional[Sequence[str]],
    ) -> Tuple[
        np.ndarray,
        Optional[np.ndarray],
        np.ndarray,
        Optional[np.ndarray],
    ]:
        hidden_dim = int(model.config.hidden_size)
        head = torch.nn.Linear(hidden_dim, self.num_classes).to(dev)
        params = list(model.parameters()) + list(head.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.config.learning_rate)

        model.train()
        head.train()
        n_rows = len(train_texts)
        bsz = self.config.batch_size
        for _ in range(self.config.epochs):
            for start in range(0, n_rows, bsz):
                batch_t = list(train_texts[start:start + bsz])
                batch_y = torch.tensor(
                    train_labels[start:start + bsz],
                    dtype=torch.long,
                    device=dev,
                )
                enc = tok(
                    batch_t,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                ).to(dev)
                optimizer.zero_grad()
                out = model(**enc)
                pooled = self._mean_pool(
                    out.last_hidden_state, enc["attention_mask"]
                )
                logits = head(pooled)
                ce = torch.nn.functional.cross_entropy(logits, batch_y)
                sup = self._supcon_loss(torch, pooled, batch_y)
                loss = ce + self.config.contrastive_weight * sup
                loss.backward()
                optimizer.step()

        va_emb = self._encode_frozen(torch, tok, model, dev, val_texts)
        te_emb = (
            self._encode_frozen(torch, tok, model, dev, test_texts)
            if test_texts
            else None
        )
        head.eval()
        with torch.no_grad():
            va_logits = (
                head(torch.tensor(va_emb, dtype=torch.float32, device=dev))
                .detach()
                .cpu()
                .numpy()
            )
            te_logits = (
                head(torch.tensor(te_emb, dtype=torch.float32, device=dev))
                .detach()
                .cpu()
                .numpy()
                if te_emb is not None
                else None
            )
        return va_logits, te_logits, va_emb, te_emb

    def fit_and_predict(
        self,
        train_texts: Sequence[str],
        train_labels: np.ndarray,
        val_texts: Sequence[str],
        test_texts: Optional[Sequence[str]],
    ) -> Tuple[
        np.ndarray,
        Optional[np.ndarray],
        np.ndarray,
        Optional[np.ndarray],
    ]:
        """Train LoRA encoder with contrastive loss or score frozen features."""
        torch, tok, model, dev = self._load_encoder()
        if hasattr(torch, "nn") and hasattr(torch, "optim"):
            return self._finetune_and_encode(
                torch, tok, model, dev,
                train_texts, train_labels, val_texts, test_texts,
            )

        tr_emb = self._encode_frozen(torch, tok, model, dev, train_texts)
        va_emb = self._encode_frozen(torch, tok, model, dev, val_texts)
        head = ContrastiveToneHead(
            num_classes=self.num_classes,
            l2_reg=self.config.l2_reg,
            contrastive_weight=self.config.contrastive_weight,
            dense_dims=6,
        )
        head.fit(tr_emb, train_labels)
        va_logits, va_sims = head.predict_logits_and_sims(va_emb)
        te_logits = None
        te_sims = None
        if test_texts:
            te_emb = self._encode_frozen(torch, tok, model, dev, test_texts)
            te_logits, te_sims = head.predict_logits_and_sims(te_emb)
        return va_logits, te_logits, va_sims, te_sims


class ToneTransformerWorker(BaseExpertWorker):
    """Worker C: Discourse marker and contrastive semantic tone classifier."""

    worker_name = "worker_c"

    def __init__(self, config: WorkerCConfig, num_classes: int) -> None:
        """Initialize Worker C with transformer/discourse config."""
        super().__init__(num_classes=num_classes)
        self.config = config
        self.extractor = DiscourseFeatureExtractor()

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
        tr_texts = [s.text for s in train_samples]
        va_texts = [s.text for s in val_samples]
        te_texts = [s.text for s in test_samples] if test_samples else None

        if self.config.backend == "deberta_lora":
            backend = DeBERTaLoraBackend(self.config, self.num_classes)
            return backend.fit_and_predict(
                tr_texts, train_labels, va_texts, te_texts
            )

        if self.config.backend != "discourse":
            raise ValueError(
                f"Unsupported Worker C backend '{self.config.backend}'."
            )

        x_tr = self.extractor.transform_batch(tr_texts)
        x_va = self.extractor.transform_batch(va_texts)
        head = ContrastiveToneHead(
            num_classes=self.num_classes,
            l2_reg=self.config.l2_reg,
            contrastive_weight=self.config.contrastive_weight,
            dense_dims=6,
        )
        head.fit(x_tr, train_labels)
        va_logits, va_sims = head.predict_logits_and_sims(x_va)
        va_aux = np.hstack([x_va[:, :6], va_sims])

        te_logits = None
        te_aux = None
        if te_texts:
            x_te = self.extractor.transform_batch(te_texts)
            te_logits, te_sims = head.predict_logits_and_sims(x_te)
            te_aux = np.hstack([x_te[:, :6], te_sims])
        return va_logits, te_logits, va_aux, te_aux
