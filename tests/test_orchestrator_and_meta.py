from pathlib import Path
import sys
import types

import numpy as np
import pytest

from kaggle_attribution.budget import RuntimeBudgetManager
from kaggle_attribution.config import config_from_dict
from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import Level1Bundle
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import softmax
from kaggle_attribution.contracts import WorkerOutput
from kaggle_attribution.meta.features import extract_passage_metadata
from kaggle_attribution.meta.features import MetaFeatureBuilder
from kaggle_attribution.meta.synthesizer import Level2Synthesizer
from kaggle_attribution.meta.threshold_optimizer import (
    BalancedAccuracyOptimizer,
)
from kaggle_attribution.oof import StratifiedFoldAssigner
from kaggle_attribution.orchestrator import ParallelLevel1Orchestrator


def _make_multi_expert_samples() -> tuple[list[PassageSample], np.ndarray]:
    samples: list[PassageSample] = []
    for i in range(36):
        mod = i % 3
        if mod == 0:
            text = (
                f"honestly i went to shop {i} and got coffee lol, "
                "kinda rainy outside."
            )
        elif mod == 1:
            text = (
                f"### Breakdown {i}\n\n"
                "- **Summary**: Furthermore it is important to note.\n"
                "- **Detail**: Comprehensive robust pipeline — done.\n"
            )
        else:
            text = (
                f"def solve_{i}(x):\n"
                "    return [v * 2 for v in x if v > 0];\n"
            )
        samples.append(PassageSample(f"m{i}", text, label=mod))
    folds = StratifiedFoldAssigner(n_folds=3, seed=42).assign(samples)
    return samples, folds


def test_parallel_orchestrator_runs_workers_and_caches(tmp_path: Path) -> None:
    cfg = config_from_dict(
        {
            "n_folds": 3,
            "class_names": ["human", "ai_prose", "code_gen"],
            "sibling_pairs": [
                {
                    "label_a": "ai_prose",
                    "label_b": "code_gen",
                    "margin_threshold": 0.35,
                }
            ],
            "cache_dir": str(tmp_path / "cache"),
            "worker_a": {"hash_dim": 64},
            "worker_b": {
                "backend": "ngram",
                "proxy_models": [{"name": "p0", "model_id": "m0"}],
            },
            "worker_c": {"backend": "discourse"},
        }
    )
    samples, folds = _make_multi_expert_samples()
    test_samples = [
        PassageSample("t0", "yeah kinda cold out today lol"),
        PassageSample("t1", "def fn(a):\n    return a + 1;\n"),
    ]
    budget = RuntimeBudgetManager(cfg.runtime_budget)
    orch = ParallelLevel1Orchestrator(cfg, budget_manager=budget)

    oof_bundle, test_bundle = orch.run(
        train_samples=samples,
        fold_assignments=folds,
        test_samples=test_samples,
    )
    assert set(oof_bundle.worker_outputs.keys()) == {
        "worker_a",
        "worker_b",
        "worker_c",
    }
    assert oof_bundle.worker_d_output is not None
    assert test_bundle is not None
    assert "level1" in budget.stage_timings

    # Second run should reuse cached WorkerOutputs seamlessly
    orch2 = ParallelLevel1Orchestrator(cfg)
    oof_cached, _ = orch2.run(samples, folds, test_samples)
    assert np.allclose(
        oof_cached.worker_outputs["worker_a"].probabilities,
        oof_bundle.worker_outputs["worker_a"].probabilities,
    )


def test_meta_feature_builder_injects_metadata_and_routing_signals() -> None:
    samples = [
        PassageSample("c0", "def f(x):\n    return x + 1;\n", label=0),
        PassageSample(
            "p1",
            "Certainly! Furthermore, this comprehensive guide explains all.",
            label=1,
        ),
    ]
    meta_arr = extract_passage_metadata(samples, short_code_word_threshold=80)
    assert meta_arr.shape == (2, 9)
    assert meta_arr[0, 6] > meta_arr[1, 6]  # higher code score
    assert meta_arr[0, 7] == 1.0  # short_code_flag triggered

    wa = WorkerOutput(
        "worker_a",
        ["c0", "p1"],
        np.array([[2.0, -2.0], [-1.5, 1.5]]),
        softmax(np.array([[2.0, -2.0], [-1.5, 1.5]])),
    )
    wc = WorkerOutput(
        "worker_c",
        ["c0", "p1"],
        np.array([[0.05, -0.05], [-2.0, 2.0]]),
        softmax(np.array([[0.05, -0.05], [-2.0, 2.0]])),
    )
    bundle = Level1Bundle(
        sample_ids=["c0", "p1"],
        worker_outputs={"worker_a": wa, "worker_c": wc},
        labels=np.array([0, 1]),
    )
    builder = MetaFeatureBuilder(
        num_classes=2, short_code_word_threshold=80, high_entropy_threshold=0.85
    )
    built = builder.build(samples, bundle)
    assert built.features.shape[0] == 2
    assert built.worker_probs_stack.shape == (2, 2, 2)
    assert built.context_features.shape[0] == 2
    # Row 0 has high Worker C entropy (~1.0) while Row 1 is confident
    assert built.worker_entropies[0, 1] > 0.9
    assert built.worker_entropies[1, 1] < 0.2


def test_level2_synthesizer_context_routing_trusts_worker_a_on_short_code(
) -> None:
    rng = np.random.default_rng(7)
    n = 60
    samples: list[PassageSample] = []
    labels = np.array([i % 2 for i in range(n)], dtype=np.int64)
    wa_logits = np.zeros((n, 2), dtype=np.float64)
    wc_logits = np.zeros((n, 2), dtype=np.float64)

    for i in range(n):
        y = int(labels[i])
        if i % 2 == 0:
            # Short code snippet: Worker A is accurate, Worker C is noisy/high-H
            text = (
                f"def fn_{i}(v):\n    return v + 1;"
                if y == 1
                else f"x = {i}; y = x * 2;"
            )
            wa_logits[i] = [2.5, -2.5] if y == 0 else [-2.5, 2.5]
            wc_logits[i] = rng.normal(0.0, 0.05, size=2)
        else:
            # Long prose: Worker C is accurate, Worker A is noisy
            text = (
                "Furthermore comprehensive discourse across multiple "
                "paragraphs demonstrates nuanced framing and structure. " * 6
            )
            wc_logits[i] = [2.5, -2.5] if y == 0 else [-2.5, 2.5]
            wa_logits[i] = rng.normal(0.0, 0.05, size=2)
        samples.append(PassageSample(f"r{i}", text, label=y))

    folds = StratifiedFoldAssigner(n_folds=3, seed=42).assign(samples)
    bundle = Level1Bundle(
        sample_ids=[s.sample_id for s in samples],
        worker_outputs={
            "worker_a": WorkerOutput(
                "worker_a",
                [s.sample_id for s in samples],
                wa_logits,
                softmax(wa_logits),
            ),
            "worker_c": WorkerOutput(
                "worker_c",
                [s.sample_id for s in samples],
                wc_logits,
                softmax(wc_logits),
            ),
        },
        fold_assignments=folds,
        labels=labels,
    )
    cfg = config_from_dict(
        {
            "n_folds": 3,
            "class_names": ["c0", "c1"],
            "meta": {"backend": "context_routed"},
        }
    )
    synth = Level2Synthesizer(cfg)
    oof_probs, _ = synth.fit_and_predict_oof(samples, bundle, folds)
    bacc = balanced_accuracy_score(labels, np.argmax(oof_probs, axis=1), 2)
    assert bacc >= 0.90


def test_level2_synthesizer_xgboost_backend_with_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeXGBClassifier:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def fit(self, x, y, sample_weight=None):
            del x, sample_weight
            self.n_cls = int(np.max(y)) + 1
            return self

        def predict_proba(self, x):
            out = np.full((x.shape[0], self.n_cls), 1.0 / self.n_cls)
            out[:, 0] += 0.2
            out /= out.sum(axis=1, keepdims=True)
            return out

    fake_xgb = types.ModuleType("xgboost")
    fake_xgb.XGBClassifier = _FakeXGBClassifier
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgb)

    samples, folds = _make_multi_expert_samples()
    n = len(samples)
    logits = np.zeros((n, 3), dtype=np.float64)
    logits[:, 0] = 1.0
    bundle = Level1Bundle(
        sample_ids=[s.sample_id for s in samples],
        worker_outputs={
            "worker_a": WorkerOutput(
                "worker_a",
                [s.sample_id for s in samples],
                logits,
                softmax(logits),
            )
        },
        fold_assignments=folds,
        labels=np.array([s.label for s in samples]),
    )
    cfg = config_from_dict(
        {
            "n_folds": 3,
            "class_names": ["a", "b", "c"],
            "meta": {"backend": "xgboost"},
        }
    )
    synth = Level2Synthesizer(cfg)
    oof_probs, te_probs = synth.fit_and_predict_oof(
        samples,
        bundle,
        folds,
        test_samples=samples[:3],
        test_bundle=Level1Bundle(
            sample_ids=[s.sample_id for s in samples[:3]],
            worker_outputs={
                "worker_a": WorkerOutput(
                    "worker_a",
                    [s.sample_id for s in samples[:3]],
                    logits[:3],
                    softmax(logits[:3]),
                )
            },
        ),
    )
    assert oof_probs.shape == (n, 3)
    assert te_probs is not None and te_probs.shape == (3, 3)


def test_balanced_accuracy_threshold_optimizer_improves_imbalanced() -> None:
    # Imbalanced 3-class problem where raw argmax under-predicts minority class
    rng = np.random.default_rng(123)
    y_true = np.array([0] * 60 + [1] * 25 + [2] * 15, dtype=np.int64)
    probs = np.zeros((100, 3), dtype=np.float64)
    for i, y in enumerate(y_true):
        base = np.array([0.55, 0.25, 0.20])
        if y == 1:
            base = np.array([0.46, 0.42, 0.12])
        elif y == 2:
            base = np.array([0.45, 0.20, 0.35])
        noise = rng.normal(0.0, 0.02, size=3)
        probs[i] = softmax(np.log(np.clip(base, 1e-3, 1.0)) + noise)

    folds = StratifiedFoldAssigner(n_folds=3, seed=42).assign(
        [PassageSample(f"t{i}", "x", int(y_true[i])) for i in range(100)]
    )
    raw_bacc = balanced_accuracy_score(y_true, np.argmax(probs, axis=1), 3)

    opt = BalancedAccuracyOptimizer(num_classes=3)
    oof_preds, oof_adj, final_offsets = opt.optimize_and_predict_oof(
        probs, y_true, folds
    )
    tuned_bacc = balanced_accuracy_score(y_true, oof_preds, 3)
    assert tuned_bacc > raw_bacc + 0.15
    assert oof_adj.shape == (100, 3)
    assert final_offsets.shape == (3,)


def test_binary_balanced_accuracy_threshold_optimizer() -> None:
    y_true = np.array([0] * 40 + [1] * 10, dtype=np.int64)
    p1 = np.concatenate(
        [
            np.linspace(0.05, 0.30, 40),
            np.linspace(0.32, 0.48, 10),
        ]
    )
    probs = np.column_stack([1.0 - p1, p1])
    folds = StratifiedFoldAssigner(n_folds=2, seed=42).assign(
        [PassageSample(f"b{i}", "txt", int(y_true[i])) for i in range(50)]
    )
    opt = BalancedAccuracyOptimizer(num_classes=2)
    preds, _, _ = opt.optimize_and_predict_oof(probs, y_true, folds)
    assert balanced_accuracy_score(y_true, preds, 2) >= 0.90
