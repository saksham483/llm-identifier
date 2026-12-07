"""Worker A: Delexicalized syntactic, POS-skeleton, and formatting parser."""

import re
from typing import Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

from kaggle_attribution.config import WorkerAConfig
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.workers.base import BaseExpertWorker
from kaggle_attribution.workers.base import MultinomialLogisticClassifier


_DETERMINERS = frozenset({"a", "an", "the", "this", "that", "these", "those"})
_AUXILIARIES = frozenset(
    {
        "is", "are", "was", "were", "be", "been", "being",
        "am", "has", "have", "had", "do", "does", "did",
        "will", "would", "can", "could", "shall", "should",
        "may", "might", "must",
    }
)
_PREPOSITIONS = frozenset(
    {
        "in", "on", "at", "to", "for", "of", "with", "by", "from",
        "into", "over", "under", "between", "through", "about", "as",
    }
)
_CONJUNCTIONS = frozenset(
    {
        "and", "or", "but", "nor", "yet", "so", "if", "while",
        "although", "though", "because", "since", "unless",
    }
)
_PRONOUNS = frozenset(
    {
        "i", "me", "my", "we", "our", "you", "your",
        "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    }
)
_DISCOURSE_ADVERBS = frozenset(
    {
        "however", "therefore", "moreover", "furthermore", "additionally",
        "consequently", "meanwhile", "nevertheless", "overall", "thus",
    }
)

_POS_ORDER = (
    "DET", "AUX", "PREP", "CONJ", "PRON", "ADV_DISC",
    "NUM", "VERB", "ADV", "ADJ", "NOUN_ABS", "LEX",
)

_RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
_RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
_RE_URL = re.compile(r"https?://\S+")
_RE_HEADING = re.compile(r"(?m)^#{1,6}\s+")
_RE_BULLET = re.compile(r"(?m)^[ \t]*[-*+]\s+")
_RE_NUMLIST = re.compile(r"(?m)^[ \t]*\d+[.)]\s+")
_RE_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
_RE_ITALIC = re.compile(r"(?<!\*)\*[^*\n]+\*(?!\*)")
_RE_COLON_LIST = re.compile(r":\s*\n+[ \t]*(?:[-*+]|\d+[.)])\s+")
_RE_BOILERPLATE = re.compile(
    r"(?im)^(?:certainly|sure|here is|below is|let's|to summarize)\b"
)
_RE_TOKEN = re.compile(r"<[A-Z_0-9]+>|[A-Za-z0-9_']+|[^\w\s]")


class Delexicalizer:
    """Strips semantic vocabulary to expose structural and formatting quirks."""

    def __init__(
        self,
        min_char_ngram: int = 3,
        max_char_ngram: int = 5,
        hash_dim: int = 512,
    ) -> None:
        """Initialize delexicalized feature parameters."""
        self.min_char_ngram = min_char_ngram
        self.max_char_ngram = max_char_ngram
        self.hash_dim = hash_dim

    def tag_token(self, token: str) -> str:
        """Map a single token to a delexicalized POS/shape symbol."""
        if token.startswith("<") and token.endswith(">"):
            return token
        if not token.isalnum() and "'" not in token:
            return token
        if token.isdigit():
            return "NUM"
        low = token.lower()
        tag = self._lookup_closed_class(low)
        if tag is not None:
            return tag
        return self._infer_morphological_pos(low)

    @staticmethod
    def _lookup_closed_class(low: str) -> Optional[str]:
        if low in _DETERMINERS:
            return "DET"
        if low in _AUXILIARIES:
            return "AUX"
        if low in _PREPOSITIONS:
            return "PREP"
        if low in _CONJUNCTIONS:
            return "CONJ"
        if low in _PRONOUNS:
            return "PRON"
        if low in _DISCOURSE_ADVERBS:
            return "ADV_DISC"
        return None

    @staticmethod
    def _infer_morphological_pos(low: str) -> str:
        if low.endswith(("ing", "ed", "ize", "ise", "ate")):
            return "VERB"
        if low.endswith("ly"):
            return "ADV"
        if low.endswith(("ous", "ive", "able", "ible", "ic", "al")):
            return "ADJ"
        if low.endswith(("tion", "sion", "ment", "ness", "ity")):
            return "NOUN_ABS"
        return "LEX"

    def delexicalize(self, text: str) -> str:
        """Replace semantic content with structural POS and markdown tags."""
        masked = _RE_FENCED_CODE.sub(" <CODE_BLOCK> ", text)
        masked = _RE_INLINE_CODE.sub(" <CODE_INLINE> ", masked)
        masked = _RE_URL.sub(" <URL> ", masked)
        masked = _RE_HEADING.sub("<HEADING> ", masked)
        masked = _RE_BULLET.sub("<BULLET> ", masked)
        masked = _RE_NUMLIST.sub("<NUMLIST> ", masked)
        tokens = _RE_TOKEN.findall(masked)
        return " ".join(self.tag_token(tok) for tok in tokens)

    def extract_structural_features(self, text: str) -> np.ndarray:
        """Extract dense formatting, markdown, and POS-distribution features."""
        n_chars = float(max(len(text), 1))
        lines = text.splitlines() or [text]
        n_lines = float(len(lines))
        line_lens = np.array([len(ln) for ln in lines], dtype=np.float64)

        skeleton = self.delexicalize(text)
        skel_tokens = skeleton.split()
        n_toks = float(max(len(skel_tokens), 1))

        tag_counts: Dict[str, int] = {pos: 0 for pos in _POS_ORDER}
        for tok in skel_tokens:
            if tok in tag_counts:
                tag_counts[tok] += 1

        md_and_punct = [
            len(_RE_HEADING.findall(text)) / n_lines,
            len(_RE_BULLET.findall(text)) / n_lines,
            len(_RE_NUMLIST.findall(text)) / n_lines,
            len(_RE_FENCED_CODE.findall(text)) / n_lines,
            len(_RE_INLINE_CODE.findall(text)) / n_toks,
            len(_RE_BOLD.findall(text)) / n_lines,
            len(_RE_ITALIC.findall(text)) / n_lines,
            len(_RE_COLON_LIST.findall(text)) / n_lines,
            len(_RE_BOILERPLATE.findall(text)) / n_lines,
            (text.count("—") + text.count("--")) / n_chars * 100.0,
            text.count(";") / n_chars * 100.0,
            text.count(":") / n_chars * 100.0,
            text.count("!") / n_chars * 100.0,
            text.count("?") / n_chars * 100.0,
            text.count("\n\n") / n_lines,
            float(np.mean(line_lens)) / 100.0,
            float(np.std(line_lens)) / 100.0,
        ]
        pos_ratios = [tag_counts[pos] / n_toks for pos in _POS_ORDER]
        return np.array(md_and_punct + pos_ratios, dtype=np.float64)

    def extract_hashed_ngrams(self, skeleton: str) -> np.ndarray:
        """Project delexicalized character n-grams via CRC32 hashing."""
        vec = np.zeros(self.hash_dim, dtype=np.float64)
        padded = f"^{skeleton}$"
        length = len(padded)
        for n in range(self.min_char_ngram, self.max_char_ngram + 1):
            if length < n:
                continue
            for idx in range(length - n + 1):
                gram = padded[idx:idx + n].encode("utf-8")
                bucket = zlib.crc32(gram) % self.hash_dim
                vec[bucket] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def transform_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Compute full delexicalized feature matrix for a batch of passages."""
        rows: List[np.ndarray] = []
        for text in texts:
            struct = self.extract_structural_features(text)
            skel = self.delexicalize(text)
            ngrams = self.extract_hashed_ngrams(skel)
            rows.append(np.concatenate([struct, ngrams]))
        return np.vstack(rows)


class DelexicalizedParserWorker(BaseExpertWorker):
    """Worker A: Delexicalized syntax, POS-tag, and markdown classifier."""

    worker_name = "worker_a"

    def __init__(self, config: WorkerAConfig, num_classes: int) -> None:
        """Initialize Worker A with parser config and target class count."""
        super().__init__(num_classes=num_classes)
        self.config = config
        self.extractor = Delexicalizer(
            min_char_ngram=config.min_char_ngram,
            max_char_ngram=config.max_char_ngram,
            hash_dim=config.hash_dim,
        )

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
        x_tr = self.extractor.transform_batch([s.text for s in train_samples])
        x_va = self.extractor.transform_batch([s.text for s in val_samples])
        clf = MultinomialLogisticClassifier(
            num_classes=self.num_classes,
            l2_reg=self.config.l2_reg,
            dense_dims=17,
        )
        clf.fit(x_tr, train_labels)

        val_logits = clf.predict_logits(x_va)
        val_aux = x_va[:, :17]
        tst_logits = None
        tst_aux = None
        if test_samples:
            x_te = self.extractor.transform_batch(
                [s.text for s in test_samples]
            )
            tst_logits = clf.predict_logits(x_te)
            tst_aux = x_te[:, :17]
        return val_logits, tst_logits, val_aux, tst_aux
