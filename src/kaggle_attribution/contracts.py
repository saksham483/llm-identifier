"""Core data contracts and numerically stable evaluation primitives."""

from dataclasses import dataclass
from dataclasses import field
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PassageSample:
    """Single text passage record for training or inference.

    Attributes:
        sample_id: Unique passage identifier.
        text: Raw passage text.
        label: Optional integer class index in [0, num_classes).
        group_id: Optional grouping key (e.g. prompt ID) for leak-free CV.
    """

    sample_id: str
    text: str
    label: Optional[int] = None
    group_id: Optional[str] = None


@dataclass
class WorkerOutput:
    """Standardized output contract returned by every Level-1 worker.

    Attributes:
        worker_name: Unique identifier for the worker.
        sample_ids: Ordered list of passage IDs matching rows.
        logits: Raw or log-probability score matrix of shape (N, C).
        probabilities: Calibrated probability matrix of shape (N, C).
        elapsed_seconds: Wall-clock compute duration.
        aux_features: Optional worker-specific numeric matrix of shape (N, K).
        metadata: Diagnostic metrics (e.g., model backend, OOF loss).
    """

    worker_name: str
    sample_ids: List[str]
    logits: np.ndarray
    probabilities: np.ndarray
    elapsed_seconds: float = 0.0
    aux_features: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate tensor shapes and finite numerical invariants."""
        self.logits = np.asarray(self.logits, dtype=np.float64)
        self.probabilities = np.asarray(self.probabilities, dtype=np.float64)
        if self.logits.ndim != 2 or self.probabilities.ndim != 2:
            raise ValueError("logits and probabilities must be 2D arrays.")
        if self.logits.shape != self.probabilities.shape:
            raise ValueError("logits and probabilities shapes must match.")
        if self.logits.shape[0] != len(self.sample_ids):
            raise ValueError("Row count must match len(sample_ids).")
        if not (
            np.all(np.isfinite(self.logits))
            and np.all(np.isfinite(self.probabilities))
        ):
            raise ValueError(f"{self.worker_name} produced NaN or Inf values.")


@dataclass
class WorkerDOutput:
    """Output returned by selective intra-lab sibling tie-breaker classifiers.

    Attributes:
        sample_ids: Ordered passage IDs matching rows.
        pair_names: Names of evaluated sibling pairs (e.g. 'gemini_4__vs__...').
        pair_probabilities: Matrix (N, P) of P(label_a | {label_a, label_b}).
        activation_mask: Boolean matrix (N, P) marking invoked rows per pair.
        logit_adjustments: Additive logit matrix (N, C) for sibling pairs.
        elapsed_seconds: Wall-clock execution time.
    """

    sample_ids: List[str]
    pair_names: List[str]
    pair_probabilities: np.ndarray
    activation_mask: np.ndarray
    logit_adjustments: np.ndarray
    elapsed_seconds: float = 0.0


@dataclass
class Level1Bundle:
    """Aligned Level-1 predictions across all workers for meta-learning."""

    sample_ids: List[str]
    worker_outputs: Dict[str, WorkerOutput]
    worker_d_output: Optional[WorkerDOutput] = None
    fold_assignments: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None


@dataclass
class MetaPrediction:
    """Final Level-2 predictions with raw and threshold-optimized classes."""

    sample_ids: List[str]
    raw_probabilities: np.ndarray
    adjusted_probabilities: np.ndarray
    predicted_indices: np.ndarray
    predicted_labels: List[str]
    thresholds: np.ndarray


@dataclass
class EvaluationReport:
    """Comprehensive OOF and validation diagnostic summary."""

    worker_balanced_accuracy: Dict[str, float]
    meta_raw_balanced_accuracy: float
    meta_tuned_balanced_accuracy: float
    confusion_matrix: List[List[int]]
    per_class_recall: Dict[str, float]
    thresholds: List[float]
    stage_timings: Dict[str, float]
    worker_d_activation_rates: Dict[str, float] = field(default_factory=dict)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax.

    Args:
        logits: Array of shape (N, C) or (C,).

    Returns:
        Probability array summing to 1 along the last axis.
    """
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise log-softmax.

    Args:
        logits: Array of shape (N, C) or (C,).

    Returns:
        Log-probability array matching input shape.
    """
    arr = np.asarray(logits, dtype=np.float64)
    max_val = np.max(arr, axis=-1, keepdims=True)
    shifted = arr - max_val
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp


def shannon_entropy(
    probabilities: np.ndarray, normalize: bool = True
) -> np.ndarray:
    """Compute per-sample Shannon entropy from probability distributions.

    Args:
        probabilities: Array of shape (N, C).
        normalize: If True, divide by log(C) to scale into [0, 1].

    Returns:
        Entropy vector of shape (N,).
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    row_sum = np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-15)
    probs = np.clip(probs / row_sum, 0.0, 1.0)
    safe_log = np.where(probs > 0.0, np.log(np.maximum(probs, 1e-15)), 0.0)
    ent = -np.sum(probs * safe_log, axis=-1)
    if normalize and probs.shape[-1] > 1:
        ent = ent / math.log(probs.shape[-1])
    return ent


def margin_top2(probabilities: np.ndarray) -> np.ndarray:
    """Return top-1 minus top-2 probability margin per sample."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape[1] < 2:
        return np.ones(probs.shape[0], dtype=np.float64)
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def jensen_shannon_divergence(
    prob_matrices: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute per-sample Jensen-Shannon divergence across multiple workers.

    Args:
        prob_matrices: Sequence of (N, C) probability matrices.

    Returns:
        Array of shape (N,) measuring inter-worker disagreement in [0, 1].
    """
    if not prob_matrices:
        raise ValueError("At least one probability matrix is required.")
    stacked = np.stack(
        [
            np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
            for p in prob_matrices
        ],
        axis=0,
    )
    stacked = stacked / np.sum(stacked, axis=-1, keepdims=True)
    mean_probs = np.mean(stacked, axis=0)
    num_classes = mean_probs.shape[-1]
    scale = math.log(num_classes) if num_classes > 1 else 1.0

    mean_ent = shannon_entropy(mean_probs, normalize=False)
    worker_ents = np.mean(
        [shannon_entropy(mat, normalize=False) for mat in stacked], axis=0
    )
    jsd = np.maximum(0.0, mean_ent - worker_ents) / scale
    return jsd


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> np.ndarray:
    """Build (num_classes, num_classes) confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return cm


def per_class_recall(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> np.ndarray:
    """Compute recall for each class index, ignoring zero-support classes."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    support = cm.sum(axis=1)
    recalls = np.zeros(num_classes, dtype=np.float64)
    valid = support > 0
    recalls[valid] = np.diag(cm)[valid] / support[valid]
    return recalls


def balanced_accuracy_score(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> float:
    """Compute macro-averaged recall (balanced accuracy) over active classes."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    support = cm.sum(axis=1)
    valid = support > 0
    if not np.any(valid):
        return 0.0
    recalls = np.diag(cm)[valid] / support[valid]
    return float(np.mean(recalls))
