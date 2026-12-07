"""Level-2 Context-Aware Meta-Learner (XGBoost & Context-Routed MoE)."""

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from kaggle_attribution.config import PipelineConfig
from kaggle_attribution.contracts import Level1Bundle
from kaggle_attribution.contracts import log_softmax
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import softmax
from kaggle_attribution.meta.features import MetaFeatureBuilder
from kaggle_attribution.meta.features import MetaFeatureMatrix
from kaggle_attribution.workers.base import MultinomialLogisticClassifier


def _balanced_sample_weights(
    labels: np.ndarray, num_classes: int
) -> np.ndarray:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    n_total = float(len(labels))
    weights = np.ones(len(labels), dtype=np.float64)
    for cls_idx in range(num_classes):
        if counts[cls_idx] > 0:
            cls_w = n_total / (float(num_classes) * counts[cls_idx])
            weights[labels == cls_idx] = cls_w
    return weights


class ContextRoutedMetaLearner:
    """Context-gated mixture of Level-1 workers plus residual meta-stacker."""

    def __init__(
        self,
        num_classes: int,
        l2_reg: float = 1.0,
    ) -> None:
        """Initialize gated context-routed meta-learner."""
        self.num_classes = num_classes
        self.l2_reg = l2_reg
        self._ctx_mean: Optional[np.ndarray] = None
        self._ctx_scale: Optional[np.ndarray] = None
        self._gate_w: Optional[np.ndarray] = None
        self._gate_b: Optional[np.ndarray] = None
        self._worker_scales: Optional[np.ndarray] = None
        self._wd_scale: float = 1.0
        self._residual = MultinomialLogisticClassifier(
            num_classes=num_classes, l2_reg=l2_reg
        )

    def _compute_log_expert(self, mat: MetaFeatureMatrix) -> np.ndarray:
        return log_softmax(mat.worker_logits_stack)

    def fit(
        self,
        mat: MetaFeatureMatrix,
        labels: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "ContextRoutedMetaLearner":
        """Fit context gating weights, worker scales, and residual head."""
        y = np.asarray(labels, dtype=np.int64)
        n_rows, n_workers, _ = mat.worker_probs_stack.shape
        ctx = mat.context_features
        self._ctx_mean = np.mean(ctx, axis=0)
        std = np.std(ctx, axis=0)
        self._ctx_scale = np.where(std > 1e-8, std, 1.0)
        ctx_norm = (ctx - self._ctx_mean) / self._ctx_scale

        w_weights = (
            _balanced_sample_weights(y, self.num_classes)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        w_weights = w_weights / max(np.sum(w_weights), 1e-12)

        log_exp = self._compute_log_expert(mat)
        wd_adj = mat.worker_d_adjustments
        d_ctx = ctx_norm.shape[1]
        y_onehot = np.zeros((n_rows, self.num_classes), dtype=np.float64)
        y_onehot[np.arange(n_rows), y] = 1.0
        reg_scale = self.l2_reg / max(float(n_rows), 1.0)

        def obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
            gw = params[: d_ctx * n_workers].reshape(d_ctx, n_workers)
            gb_end = d_ctx * n_workers + n_workers
            gb = params[d_ctx * n_workers:gb_end]
            gamma = np.clip(params[gb_end:gb_end + n_workers], -3.0, 3.0)
            wd_s = params[-1]

            scales = np.exp(gamma)
            scaled_exp = log_exp * scales[None, :, None]
            alphas = softmax(ctx_norm @ gw + gb)  # (N, W)
            blended_logits = (
                np.einsum("nw,nwc->nc", alphas, scaled_exp) + wd_s * wd_adj
            )
            lsm = log_softmax(blended_logits)
            probs = np.exp(lsm)

            ce = -np.sum(w_weights[:, None] * y_onehot * lsm)
            reg = 0.5 * reg_scale * (
                float(np.sum(gw * gw))
                + float(np.sum(gamma * gamma))
                + wd_s * wd_s
            )
            diff_logits = w_weights[:, None] * (probs - y_onehot)
            grad_alpha = np.einsum("nc,nwc->nw", diff_logits, scaled_exp)
            dot = np.sum(grad_alpha * alphas, axis=1, keepdims=True)
            grad_gate = alphas * (grad_alpha - dot)

            grad_gw = ctx_norm.T @ grad_gate + reg_scale * gw
            grad_gb = np.sum(grad_gate, axis=0)
            grad_gamma = (
                np.einsum("nc,nw,nwc->w", diff_logits, alphas, scaled_exp)
                + reg_scale * gamma
            )
            grad_wd = np.sum(diff_logits * wd_adj) + reg_scale * wd_s
            grads = np.concatenate(
                [grad_gw.ravel(), grad_gb, grad_gamma, np.array([grad_wd])]
            )
            return float(ce + reg), grads

        init = np.zeros(
            d_ctx * n_workers + 2 * n_workers + 1, dtype=np.float64
        )
        init[-1] = 1.0
        res = minimize(
            obj,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 250},
        )
        gb_end = d_ctx * n_workers + n_workers
        self._gate_w = res.x[: d_ctx * n_workers].reshape(d_ctx, n_workers)
        self._gate_b = res.x[d_ctx * n_workers:gb_end]
        self._worker_scales = np.exp(
            np.clip(res.x[gb_end:gb_end + n_workers], -3.0, 3.0)
        )
        self._wd_scale = float(res.x[-1])

        self._residual = MultinomialLogisticClassifier(
            num_classes=self.num_classes, l2_reg=max(self.l2_reg * 4.0, 4.0)
        )
        self._residual.fit(mat.features, y, sample_weight=w_weights)
        return self

    def predict_proba(self, mat: MetaFeatureMatrix) -> np.ndarray:
        """Predict context-routed probabilities combining gating & residual."""
        if (
            self._gate_w is None
            or self._gate_b is None
            or self._worker_scales is None
            or self._ctx_mean is None
            or self._ctx_scale is None
        ):
            raise RuntimeError("ContextRoutedMetaLearner must be fitted.")
        ctx_norm = (mat.context_features - self._ctx_mean) / self._ctx_scale
        alphas = softmax(ctx_norm @ self._gate_w + self._gate_b)
        scaled_exp = (
            self._compute_log_expert(mat) * self._worker_scales[None, :, None]
        )
        routed_logits = (
            np.einsum("nw,nwc->nc", alphas, scaled_exp)
            + self._wd_scale * mat.worker_d_adjustments
        )
        res_lsm = log_softmax(self._residual.predict_logits(mat.features))
        routed_lsm = log_softmax(routed_logits)
        return softmax(0.80 * routed_lsm + 0.20 * res_lsm)


class XGBoostMetaLearner:
    """Gradient-boosted tree meta-learner for Kaggle GPU/CPU stacking."""

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize XGBoost meta-learner from PipelineConfig."""
        self.config = config
        self._model = None

    def fit(
        self,
        mat: MetaFeatureMatrix,
        labels: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "XGBoostMetaLearner":
        """Fit XGBClassifier on stacked Level-2 features."""
        import xgboost as xgb

        meta_cfg = self.config.meta
        weights = (
            _balanced_sample_weights(labels, self.config.num_classes)
            if sample_weight is None
            else sample_weight
        )
        clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=self.config.num_classes,
            n_estimators=meta_cfg.n_estimators,
            max_depth=meta_cfg.max_depth,
            learning_rate=meta_cfg.learning_rate,
            subsample=meta_cfg.subsample,
            colsample_bytree=meta_cfg.colsample_bytree,
            reg_lambda=meta_cfg.l2_reg,
            random_state=self.config.seed,
            eval_metric="mlogloss",
        )
        clf.fit(mat.features, labels, sample_weight=weights)
        self._model = clf
        return self

    def predict_proba(self, mat: MetaFeatureMatrix) -> np.ndarray:
        """Predict class probabilities from fitted XGBoost model."""
        if self._model is None:
            raise RuntimeError("XGBoostMetaLearner must be fitted first.")
        probs = np.asarray(
            self._model.predict_proba(mat.features), dtype=np.float64
        )
        row_sums = np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
        return probs / row_sums


class Level2Synthesizer:
    """Runs outer-fold OOF meta-learning and test prediction averaging."""

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize Level-2 synthesizer."""
        self.config = config
        self.feature_builder = MetaFeatureBuilder(
            num_classes=config.num_classes,
            short_code_word_threshold=config.meta.short_code_word_threshold,
            high_entropy_threshold=config.meta.high_entropy_threshold,
        )

    def _resolve_backend(self) -> str:
        req = self.config.meta.backend
        if req == "context_routed":
            return "context_routed"
        if req == "xgboost":
            return "xgboost"
        if req == "auto":
            try:
                import xgboost  # noqa: F401

                return "xgboost"
            except ImportError:
                return "context_routed"
        raise ValueError(f"Unsupported Level-2 meta backend '{req}'.")

    def _make_learner(self, backend: str):
        if backend == "xgboost":
            return XGBoostMetaLearner(self.config)
        return ContextRoutedMetaLearner(
            num_classes=self.config.num_classes, l2_reg=self.config.meta.l2_reg
        )

    @staticmethod
    def _slice_meta(
        mat: MetaFeatureMatrix, idx: np.ndarray
    ) -> MetaFeatureMatrix:
        return MetaFeatureMatrix(
            features=mat.features[idx],
            worker_probs_stack=mat.worker_probs_stack[idx],
            worker_logits_stack=mat.worker_logits_stack[idx],
            worker_d_adjustments=mat.worker_d_adjustments[idx],
            passage_metadata=mat.passage_metadata[idx],
            worker_entropies=mat.worker_entropies[idx],
            context_features=mat.context_features[idx],
            worker_names=mat.worker_names,
        )

    def fit_and_predict_oof(
        self,
        train_samples: Sequence[PassageSample],
        oof_bundle: Level1Bundle,
        fold_assignments: np.ndarray,
        test_samples: Optional[Sequence[PassageSample]] = None,
        test_bundle: Optional[Level1Bundle] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Train Level-2 meta-learner via strict outer K-fold CV."""
        if oof_bundle.labels is None:
            raise ValueError("oof_bundle.labels is required for Level-2 fit.")

        labels = oof_bundle.labels
        folds = np.asarray(fold_assignments, dtype=np.int64)
        train_meta = self.feature_builder.build(train_samples, oof_bundle)
        test_meta = (
            self.feature_builder.build(test_samples, test_bundle)
            if (test_samples is not None and test_bundle is not None)
            else None
        )

        backend = self._resolve_backend()
        n_train = len(train_samples)
        oof_probs = np.zeros(
            (n_train, self.config.num_classes), dtype=np.float64
        )
        test_prob_sum: Optional[np.ndarray] = None
        unique_folds = sorted(np.unique(folds).tolist())

        for fold_idx in unique_folds:
            tr_idx = np.where(folds != fold_idx)[0]
            va_idx = np.where(folds == fold_idx)[0]

            learner = self._make_learner(backend)
            learner.fit(self._slice_meta(train_meta, tr_idx), labels[tr_idx])
            oof_probs[va_idx] = learner.predict_proba(
                self._slice_meta(train_meta, va_idx)
            )

            if test_meta is not None:
                pred_te = learner.predict_proba(test_meta)
                test_prob_sum = (
                    pred_te.copy()
                    if test_prob_sum is None
                    else test_prob_sum + pred_te
                )

        test_probs: Optional[np.ndarray] = None
        if test_prob_sum is not None:
            test_probs = test_prob_sum / float(max(len(unique_folds), 1))
            test_probs /= np.maximum(
                np.sum(test_probs, axis=1, keepdims=True), 1e-12
            )
        return oof_probs, test_probs
