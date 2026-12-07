import math
from pathlib import Path

import numpy as np
import pytest

from kaggle_attribution.config import load_pipeline_config
from kaggle_attribution.config import PipelineConfig
from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import confusion_matrix
from kaggle_attribution.contracts import jensen_shannon_divergence
from kaggle_attribution.contracts import log_softmax
from kaggle_attribution.contracts import margin_top2
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import per_class_recall
from kaggle_attribution.contracts import shannon_entropy
from kaggle_attribution.contracts import softmax
from kaggle_attribution.contracts import WorkerOutput


def test_load_default_pipeline_config() -> None:
    cfg_path = Path("configs/default_pipeline.yaml")
    cfg = load_pipeline_config(cfg_path)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.n_folds == 5
    assert cfg.num_classes == 5
    assert cfg.runtime_budget.max_runtime_seconds == 32400
    assert cfg.runtime_budget.level1_thinking_budget == "low"
    assert cfg.runtime_budget.level2_thinking_budget == "xhigh"
    assert len(cfg.sibling_pairs) == 1
    assert cfg.sibling_pairs[0].label_a == "gemini_4"


def test_config_rejects_invalid_sibling_pair(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "\n".join(
            [
                "class_names: [human, gpt]",
                "n_folds: 3",
                "sibling_pairs:",
                "  - label_a: human",
                "    label_b: unknown_model",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown_model"):
        load_pipeline_config(bad_yaml)


def test_config_rejects_invalid_budget_shares(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_budget.yaml"
    bad_yaml.write_text(
        "\n".join(
            [
                "class_names: [human, gpt]",
                "n_folds: 3",
                "runtime_budget:",
                "  max_runtime_seconds: 100",
                "  level1_share: 0.7",
                "  worker_d_share: 0.3",
                "  level2_share: 0.2",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shares"):
        load_pipeline_config(bad_yaml)


def test_softmax_and_log_softmax_stability() -> None:
    logits = np.array([[1000.0, 999.0, 998.0], [0.0, 0.0, 0.0]])
    probs = softmax(logits)
    assert np.allclose(probs.sum(axis=1), [1.0, 1.0])
    assert np.allclose(probs[1], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    lsm = log_softmax(logits)
    assert np.allclose(np.exp(lsm), probs)


def test_entropy_margin_and_js_divergence() -> None:
    certain = np.array([[1.0, 0.0, 0.0]])
    uniform = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]])
    assert shannon_entropy(certain, normalize=True)[0] == pytest.approx(0.0)
    assert shannon_entropy(uniform, normalize=True)[0] == pytest.approx(1.0)
    assert shannon_entropy(uniform, normalize=False)[0] == pytest.approx(
        math.log(3.0)
    )

    probs = np.array([[0.65, 0.25, 0.10]])
    assert margin_top2(probs)[0] == pytest.approx(0.40)

    identical = [
        np.array([[0.7, 0.3], [0.2, 0.8]]),
        np.array([[0.7, 0.3], [0.2, 0.8]]),
    ]
    assert np.allclose(jensen_shannon_divergence(identical), [0.0, 0.0])

    divergent = [
        np.array([[0.99, 0.01]]),
        np.array([[0.01, 0.99]]),
    ]
    assert jensen_shannon_divergence(divergent)[0] > 0.5


def test_balanced_accuracy_and_confusion_matrix() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred_maj = np.array([0, 0, 0, 0, 0, 0])
    assert balanced_accuracy_score(y_true, y_pred_maj, num_classes=2) == (
        pytest.approx(0.5)
    )

    y_pred_good = np.array([0, 0, 0, 1, 1, 1])
    assert balanced_accuracy_score(y_true, y_pred_good, num_classes=2) == (
        pytest.approx((0.75 + 1.0) / 2.0)
    )

    cm = confusion_matrix(y_true, y_pred_good, num_classes=2)
    assert cm.tolist() == [[3, 1], [0, 2]]
    recalls = per_class_recall(y_true, y_pred_good, num_classes=2)
    assert np.allclose(recalls, [0.75, 1.0])


def test_passage_sample_and_worker_output_validation() -> None:
    sample = PassageSample(sample_id="s1", text="hello world", label=0)
    assert sample.sample_id == "s1"

    logits = np.array([[2.0, 0.5], [0.1, 1.2]])
    probs = softmax(logits)
    out = WorkerOutput(
        worker_name="worker_a",
        sample_ids=["s1", "s2"],
        logits=logits,
        probabilities=probs,
        elapsed_seconds=0.12,
    )
    assert out.probabilities.shape == (2, 2)

    with pytest.raises(ValueError, match="2D"):
        WorkerOutput(
            worker_name="bad",
            sample_ids=["s1"],
            logits=np.array([1.0, 2.0]),
            probabilities=np.array([0.5, 0.5]),
        )

    with pytest.raises(ValueError, match="NaN"):
        WorkerOutput(
            worker_name="bad",
            sample_ids=["s1"],
            logits=np.array([[np.nan, 0.0]]),
            probabilities=np.array([[0.5, 0.5]]),
        )


def test_config_fingerprint_and_validation_edge_cases(tmp_path: Path) -> None:
    cfg = load_pipeline_config("configs/default_pipeline.yaml")
    assert len(cfg.fingerprint()) == 16
    assert cfg.label_to_index["human"] == 0

    bad_folds = tmp_path / "bad_folds.yaml"
    bad_folds.write_text("n_folds: 1\nclass_names: [a, b]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="n_folds"):
        load_pipeline_config(bad_folds)

    dup_cls = tmp_path / "dup.yaml"
    dup_cls.write_text("n_folds: 2\nclass_names: [a, a]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicates"):
        load_pipeline_config(dup_cls)
