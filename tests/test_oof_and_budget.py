from pathlib import Path

import numpy as np
import pytest

from kaggle_attribution.budget import RuntimeBudgetExceededError
from kaggle_attribution.budget import RuntimeBudgetManager
from kaggle_attribution.config import RuntimeBudgetConfig
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import softmax
from kaggle_attribution.contracts import WorkerOutput
from kaggle_attribution.oof import FeatureCache
from kaggle_attribution.oof import OOFAlignmentValidator
from kaggle_attribution.oof import StratifiedFoldAssigner


def test_stratified_fold_assigner_deterministic_and_balanced() -> None:
    samples = [
        PassageSample(sample_id=f"s{i}", text=f"txt {i}", label=i % 3)
        for i in range(30)
    ]
    assigner = StratifiedFoldAssigner(n_folds=5, seed=42)
    folds_a = assigner.assign(samples)
    folds_b = assigner.assign(samples)
    assert np.array_equal(folds_a, folds_b)
    assert set(folds_a.tolist()) == {0, 1, 2, 3, 4}

    for fold in range(5):
        fold_labels = [
            samples[idx].label
            for idx in range(len(samples))
            if folds_a[idx] == fold
        ]
        assert sorted(fold_labels) == [0, 0, 1, 1, 2, 2]


def test_stratified_group_isolation() -> None:
    samples = []
    for grp in range(10):
        for copy in range(3):
            samples.append(
                PassageSample(
                    sample_id=f"g{grp}_c{copy}",
                    text="grouped",
                    label=grp % 2,
                    group_id=f"prompt_{grp}",
                )
            )
    assigner = StratifiedFoldAssigner(n_folds=5, seed=7)
    folds = assigner.assign(samples)
    seen_groups: dict[str, int] = {}
    for sample, fold in zip(samples, folds):
        assert sample.group_id is not None
        if sample.group_id in seen_groups:
            assert seen_groups[sample.group_id] == int(fold)
        else:
            seen_groups[sample.group_id] = int(fold)


def test_oof_alignment_validator_catches_misalignment() -> None:
    validator = OOFAlignmentValidator(n_folds=2, num_classes=2)
    ids = ["a", "b", "c", "d"]
    folds = np.array([0, 0, 1, 1])
    logits = np.array([[1.0, 0.0], [0.0, 1.0], [1.2, 0.1], [0.2, 1.1]])
    out_ok = WorkerOutput("wa", ids, logits, softmax(logits))
    out_bad_order = WorkerOutput(
        "wb", ["b", "a", "c", "d"], logits, softmax(logits)
    )

    validator.validate_bundle(ids, folds, {"wa": out_ok})

    with pytest.raises(ValueError, match="sample_ids"):
        validator.validate_bundle(
            ids, folds, {"wa": out_ok, "wb": out_bad_order}
        )

    with pytest.raises(ValueError, match="fold"):
        validator.validate_bundle(ids, np.array([0, 0, 1, 2]), {"wa": out_ok})


def test_feature_cache_roundtrip_and_fingerprint_invalidation(
    tmp_path: Path,
) -> None:
    cache = FeatureCache(cache_dir=tmp_path, fingerprint="abc123")
    logits = np.array([[1.5, -0.5], [-0.2, 0.8]])
    out = WorkerOutput(
        worker_name="worker_b",
        sample_ids=["x1", "x2"],
        logits=logits,
        probabilities=softmax(logits),
        elapsed_seconds=1.25,
        aux_features=np.array([[0.4, 0.1], [0.9, 0.2]]),
        metadata={"backend": "ngram"},
    )
    cache.save_worker_output("oof", out)
    loaded = cache.load_worker_output("oof", "worker_b")
    assert loaded is not None
    assert loaded.sample_ids == ["x1", "x2"]
    assert np.allclose(loaded.logits, logits)
    assert loaded.aux_features is not None
    assert np.allclose(loaded.aux_features, out.aux_features)

    other_cache = FeatureCache(cache_dir=tmp_path, fingerprint="different")
    assert other_cache.load_worker_output("oof", "worker_b") is None


def test_runtime_budget_manager_stages_and_limits() -> None:
    cfg = RuntimeBudgetConfig(
        max_runtime_seconds=100.0,
        level1_share=0.70,
        worker_d_share=0.20,
        level2_share=0.10,
        level1_thinking_budget="low",
        level2_thinking_budget="xhigh",
    )
    mgr = RuntimeBudgetManager(cfg, clock=lambda: 0.0)
    assert mgr.stage_budget("level1") == pytest.approx(70.0)
    assert mgr.stage_budget("worker_d") == pytest.approx(20.0)
    assert mgr.stage_budget("level2") == pytest.approx(10.0)
    assert mgr.thinking_tier("level1") == "low"
    assert mgr.thinking_tier("level2") == "xhigh"

    now = [0.0]
    timed_mgr = RuntimeBudgetManager(cfg, clock=lambda: now[0])
    with timed_mgr.track_stage("level1"):
        now[0] = 5.0
    assert timed_mgr.stage_timings["level1"] == pytest.approx(5.0)
    assert timed_mgr.remaining_total() == pytest.approx(95.0)

    now[0] = 105.0
    with pytest.raises(RuntimeBudgetExceededError):
        timed_mgr.check_budget(strict=True)
