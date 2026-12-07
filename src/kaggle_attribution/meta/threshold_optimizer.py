"""Balanced-accuracy threshold and class-prior multiplier optimizer."""

import math
from typing import Tuple

import numpy as np

from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import softmax


class BalancedAccuracyOptimizer:
    """Optimizes binary threshold or multi-class log-prior offsets for bAcc."""

    def __init__(
        self,
        num_classes: int,
        n_sweeps: int = 4,
        max_offset: float = 2.0,
    ) -> None:
        """Initialize threshold optimizer.

        Args:
            num_classes: Number of target classes (>= 2).
            n_sweeps: Coordinate ascent passes for multi-class optimization.
            max_offset: Bound on absolute log-prior offset magnitude.
        """
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        self.num_classes = num_classes
        self.n_sweeps = n_sweeps
        self.max_offset = max_offset

    @staticmethod
    def apply_offsets(
        probabilities: np.ndarray, offsets: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply log-prior offsets and return (pred_indices, adj_probs)."""
        log_p = np.log(np.clip(probabilities, 1e-12, 1.0))
        adjusted_logits = log_p + offsets[None, :]
        preds = np.argmax(adjusted_logits, axis=1)
        return preds, softmax(adjusted_logits)

    def _fit_binary(
        self, probabilities: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        p1 = probabilities[:, 1]
        order = np.argsort(p1)
        sorted_p = p1[order]
        unique_mids = 0.5 * (sorted_p[:-1] + sorted_p[1:])
        candidates = np.unique(
            np.concatenate([np.array([0.05, 0.5, 0.95]), unique_mids])
        )
        best_tau = 0.5
        best_score = -1.0
        for tau in candidates:
            preds = (p1 >= tau).astype(np.int64)
            score = balanced_accuracy_score(labels, preds, 2)
            if score > best_score:
                best_score = score
                best_tau = float(tau)
        tau_safe = min(max(best_tau, 1e-6), 1.0 - 1e-6)
        bias_1 = math.log((1.0 - tau_safe) / tau_safe)
        return np.array([0.0, bias_1], dtype=np.float64)

    def _fit_multiclass(
        self, probabilities: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        log_p = np.log(np.clip(probabilities, 1e-12, 1.0))
        counts = np.bincount(labels, minlength=self.num_classes).astype(
            np.float64
        )
        priors = np.maximum(counts / max(float(len(labels)), 1.0), 1e-4)
        inv_prior_init = np.clip(
            -np.log(priors), -self.max_offset, self.max_offset
        )
        inv_prior_init -= np.mean(inv_prior_init)

        starts = [
            np.zeros(self.num_classes, dtype=np.float64),
            inv_prior_init,
        ]
        best_offsets = starts[0]
        best_obj = -1.0

        for start in starts:
            offsets = start.copy()
            base_score = balanced_accuracy_score(
                labels,
                np.argmax(log_p + offsets[None, :], axis=1),
                self.num_classes,
            )
            obj_val = base_score - 1e-4 * float(np.mean(offsets ** 2))
            offsets, obj_val = self._coordinate_ascent(
                log_p, labels, offsets, obj_val
            )
            if obj_val > best_obj:
                best_obj = obj_val
                best_offsets = offsets

        best_offsets -= np.mean(best_offsets)
        return np.clip(best_offsets, -self.max_offset, self.max_offset)

    def _coordinate_ascent(
        self,
        log_p: np.ndarray,
        labels: np.ndarray,
        offsets: np.ndarray,
        best_obj: float,
    ) -> Tuple[np.ndarray, float]:
        for _ in range(self.n_sweeps):
            improved = False
            for cls_idx in range(self.num_classes):
                other_mask = np.arange(self.num_classes) != cls_idx
                other_max = np.max(
                    log_p[:, other_mask] + offsets[None, other_mask], axis=1
                )
                thresholds = np.clip(
                    other_max - log_p[:, cls_idx],
                    -self.max_offset,
                    self.max_offset,
                )
                q_grid = np.linspace(0.05, 0.95, 19)
                cands = np.unique(
                    np.concatenate(
                        [
                            np.array([0.0, offsets[cls_idx]]),
                            np.quantile(thresholds, q_grid),
                        ]
                    )
                )
                for cand in cands:
                    trial = offsets.copy()
                    trial[cls_idx] = float(cand)
                    preds = np.argmax(log_p + trial[None, :], axis=1)
                    score = balanced_accuracy_score(
                        labels, preds, self.num_classes
                    )
                    obj_val = score - 1e-4 * float(np.mean(trial ** 2))
                    if obj_val > best_obj + 1e-9:
                        best_obj = obj_val
                        offsets = trial
                        improved = True
            if not improved:
                break
        return offsets, best_obj

    def fit(
        self, probabilities: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        """Fit decision offsets maximizing Balanced Accuracy."""
        probs = np.asarray(probabilities, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if self.num_classes == 2:
            return self._fit_binary(probs, y)
        return self._fit_multiclass(probs, y)

    def optimize_and_predict_oof(
        self,
        oof_probabilities: np.ndarray,
        labels: np.ndarray,
        fold_assignments: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate threshold tuning strictly OOF, then fit final offsets.

        Returns:
            Tuple of (oof_preds, oof_adjusted_probs, final_full_oof_offsets).
        """
        probs = np.asarray(oof_probabilities, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        folds = np.asarray(fold_assignments, dtype=np.int64)

        oof_preds = np.zeros(len(y), dtype=np.int64)
        oof_adj = np.zeros_like(probs)

        for fold_idx in sorted(np.unique(folds).tolist()):
            tr_mask = folds != fold_idx
            va_mask = folds == fold_idx
            fold_offsets = self.fit(probs[tr_mask], y[tr_mask])
            preds, adj = self.apply_offsets(probs[va_mask], fold_offsets)
            oof_preds[va_mask] = preds
            oof_adj[va_mask] = adj

        final_offsets = self.fit(probs, y)
        return oof_preds, oof_adj, final_offsets
