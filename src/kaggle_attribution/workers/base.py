"""Base worker contract and shared regularized multinomial classifier."""

from abc import ABC
from abc import abstractmethod
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import log_softmax
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import softmax
from kaggle_attribution.contracts import WorkerOutput


class MultinomialLogisticClassifier:
    """L2-regularized multinomial logistic classifier via L-BFGS-B.

    Attributes:
        num_classes: Number of target classes.
        l2_reg: L2 regularization strength.
    """

    def __init__(
        self,
        num_classes: int,
        l2_reg: float = 1.0,
        dense_dims: Optional[int] = None,
    ) -> None:
        """Initialize classifier hyperparameters."""
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        self.num_classes = num_classes
        self.l2_reg = l2_reg
        self.dense_dims = dense_dims
        self._mean: Optional[np.ndarray] = None
        self._scale: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None
        self._bias: Optional[np.ndarray] = None

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "MultinomialLogisticClassifier":
        """Fit standardized multinomial logistic weights.

        Args:
            features: Numeric matrix of shape (N, D).
            labels: Integer class array of shape (N,).
            sample_weight: Optional sample weights of shape (N,).

        Returns:
            Fitted classifier instance.
        """
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        n_samples, n_features = x.shape

        mean = np.zeros(n_features, dtype=np.float64)
        scale = np.ones(n_features, dtype=np.float64)
        d_lim = n_features if self.dense_dims is None else min(
            self.dense_dims, n_features
        )
        if d_lim > 0:
            mean[:d_lim] = np.mean(x[:, :d_lim], axis=0)
            std = np.std(x[:, :d_lim], axis=0)
            scale[:d_lim] = np.where(std > 1e-8, std, 1.0)
        self._mean = mean
        self._scale = scale
        x_norm = (x - self._mean) / self._scale

        weights_vec = (
            np.ones(n_samples, dtype=np.float64)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        weights_vec = weights_vec / max(np.sum(weights_vec), 1e-12)

        y_onehot = np.zeros((n_samples, self.num_classes), dtype=np.float64)
        y_onehot[np.arange(n_samples), y] = 1.0

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[: n_features * self.num_classes].reshape(
                n_features, self.num_classes
            )
            b = params[n_features * self.num_classes:]
            logits = x_norm @ w + b
            lsm = log_softmax(logits)
            probs = np.exp(lsm)

            ce = -np.sum(weights_vec[:, None] * y_onehot * lsm)
            reg = 0.5 * self.l2_reg * float(np.sum(w * w)) / max(n_samples, 1)
            loss = float(ce + reg)

            diff = weights_vec[:, None] * (probs - y_onehot)
            grad_w = x_norm.T @ diff + (self.l2_reg / max(n_samples, 1)) * w
            grad_b = np.sum(diff, axis=0)
            return loss, np.concatenate([grad_w.ravel(), grad_b])

        init = np.zeros(
            n_features * self.num_classes + self.num_classes, dtype=np.float64
        )
        res = minimize(
            loss_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 250},
        )
        self._weights = res.x[: n_features * self.num_classes].reshape(
            n_features, self.num_classes
        )
        self._bias = res.x[n_features * self.num_classes:]
        return self

    def predict_logits(self, features: np.ndarray) -> np.ndarray:
        """Compute raw class logits for input features."""
        if (
            self._weights is None
            or self._bias is None
            or self._mean is None
            or self._scale is None
        ):
            raise RuntimeError("Classifier must be fitted before prediction.")
        x = np.asarray(features, dtype=np.float64)
        x_norm = (x - self._mean) / self._scale
        return x_norm @ self._weights + self._bias

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Compute calibrated class probabilities."""
        return softmax(self.predict_logits(features))


class BaseExpertWorker(ABC):
    """Abstract base class enforcing strict K-fold OOF alignment."""

    worker_name: str = "base_worker"

    def __init__(self, num_classes: int) -> None:
        """Initialize worker with class count."""
        self.num_classes = num_classes

    @abstractmethod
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
        """Train on a single fold and predict on validation and test splits.

        Returns:
            Tuple of (val_logits, test_logits, val_aux, test_aux).
        """

    def fit_and_predict_oof(
        self,
        train_samples: Sequence[PassageSample],
        fold_assignments: np.ndarray,
        test_samples: Optional[Sequence[PassageSample]] = None,
    ) -> Tuple[WorkerOutput, Optional[WorkerOutput]]:
        """Run strict out-of-fold training and optional test inference.

        Args:
            train_samples: Training passages with integer labels.
            fold_assignments: Fold index array aligned with train_samples.
            test_samples: Optional test passages for fold-averaged inference.

        Returns:
            Tuple of (oof_output, test_output).
        """
        t0 = time.monotonic()
        n_train = len(train_samples)
        folds = np.asarray(fold_assignments, dtype=np.int64)
        unique_folds = sorted(np.unique(folds).tolist())
        labels = np.array(
            [self._require_label(s) for s in train_samples], dtype=np.int64
        )

        oof_logits = np.zeros((n_train, self.num_classes), dtype=np.float64)
        oof_aux: Optional[np.ndarray] = None
        test_logits_sum: Optional[np.ndarray] = None
        test_aux_sum: Optional[np.ndarray] = None

        for fold_idx in unique_folds:
            tr_idx = np.where(folds != fold_idx)[0]
            va_idx = np.where(folds == fold_idx)[0]
            tr_sub = [train_samples[i] for i in tr_idx]
            va_sub = [train_samples[i] for i in va_idx]

            val_logits, tst_logits, val_aux, tst_aux = (
                self._fit_and_predict_fold(
                    tr_sub,
                    labels[tr_idx],
                    va_sub,
                    test_samples,
                    fold_idx,
                )
            )
            oof_logits[va_idx] = val_logits

            if val_aux is not None:
                if oof_aux is None:
                    oof_aux = np.zeros(
                        (n_train, val_aux.shape[1]), dtype=np.float64
                    )
                oof_aux[va_idx] = val_aux

            if tst_logits is not None:
                test_logits_sum = (
                    tst_logits.copy()
                    if test_logits_sum is None
                    else test_logits_sum + tst_logits
                )
            if tst_aux is not None:
                test_aux_sum = (
                    tst_aux.copy()
                    if test_aux_sum is None
                    else test_aux_sum + tst_aux
                )

        elapsed = time.monotonic() - t0
        oof_probs = softmax(oof_logits)
        oof_bacc = balanced_accuracy_score(
            labels, np.argmax(oof_probs, axis=1), self.num_classes
        )
        metadata: Dict[str, Any] = {"oof_balanced_accuracy": oof_bacc}

        oof_output = WorkerOutput(
            worker_name=self.worker_name,
            sample_ids=[s.sample_id for s in train_samples],
            logits=oof_logits,
            probabilities=oof_probs,
            elapsed_seconds=elapsed,
            aux_features=oof_aux,
            metadata=metadata,
        )

        test_output: Optional[WorkerOutput] = None
        if test_samples is not None and test_logits_sum is not None:
            n_folds = max(len(unique_folds), 1)
            avg_logits = test_logits_sum / float(n_folds)
            avg_aux = (
                None if test_aux_sum is None else test_aux_sum / float(n_folds)
            )
            test_output = WorkerOutput(
                worker_name=self.worker_name,
                sample_ids=[s.sample_id for s in test_samples],
                logits=avg_logits,
                probabilities=softmax(avg_logits),
                elapsed_seconds=elapsed,
                aux_features=avg_aux,
                metadata={"n_folds_averaged": n_folds},
            )
        return oof_output, test_output

    @staticmethod
    def _require_label(sample: PassageSample) -> int:
        if sample.label is None:
            raise ValueError(
                f"Training sample '{sample.sample_id}' has no label."
            )
        return int(sample.label)
