import numpy as np

from kaggle_attribution.config import WorkerAConfig
from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.oof import StratifiedFoldAssigner
from kaggle_attribution.workers.worker_a import DelexicalizedParserWorker
from kaggle_attribution.workers.worker_a import Delexicalizer


def test_delexicalizer_strips_semantic_vocabulary() -> None:
    delex = Delexicalizer()
    text_a = "The quick dogs quickly chased happy cats in the park."
    text_b = "The quiet birds quickly watched silver fish in the lake."

    skel_a = delex.delexicalize(text_a)
    skel_b = delex.delexicalize(text_b)

    assert "dogs" not in skel_a
    assert "cats" not in skel_a
    assert "birds" not in skel_b
    assert skel_a == skel_b


def test_delexicalizer_captures_markdown_and_code_quirks() -> None:
    delex = Delexicalizer()
    md_text = (
        "## Overview\n\n"
        "- **First point**: item one; check `foo()`.\n"
        "- **Second point**: item two — detail.\n\n"
        "```python\nx = 1\n```\n"
    )
    feats = delex.extract_structural_features(md_text)
    assert feats.ndim == 1
    assert feats.shape[0] >= 16
    assert feats[0] > 0.0  # heading signal
    assert feats[1] > 0.0  # bullet signal
    assert feats[3] > 0.0  # fenced code block signal


def test_worker_a_oof_and_test_predictions_distinguish_structure() -> None:
    samples = []
    for idx in range(24):
        if idx % 2 == 0:
            text = (
                f"well i went down to street {idx} and saw three cars, "
                "honestly didnt expect rain today lol."
            )
            label = 0
        else:
            text = (
                f"## Summary {idx}\n\n"
                "- **Key Finding**: Systematic evaluation confirms.\n"
                "- **Methodology**: Structured analysis — key metric.\n"
            )
            label = 1
        samples.append(
            PassageSample(sample_id=f"s{idx}", text=text, label=label)
        )

    folds = StratifiedFoldAssigner(n_folds=3, seed=42).assign(samples)
    test_samples = [
        PassageSample(
            sample_id="t0",
            text="went down the road and saw nothing special today lol.",
        ),
        PassageSample(
            sample_id="t1",
            text="## Result\n\n- **Point**: Structured overview — done.\n",
        ),
    ]

    worker = DelexicalizedParserWorker(
        config=WorkerAConfig(hash_dim=128, l2_reg=0.5),
        num_classes=2,
    )
    oof_out, test_out = worker.fit_and_predict_oof(
        train_samples=samples,
        fold_assignments=folds,
        test_samples=test_samples,
    )

    assert oof_out.worker_name == "worker_a"
    assert oof_out.probabilities.shape == (24, 2)
    assert np.allclose(oof_out.probabilities.sum(axis=1), 1.0)
    assert oof_out.aux_features is not None

    oof_preds = np.argmax(oof_out.probabilities, axis=1)
    y_true = np.array([s.label for s in samples])
    assert balanced_accuracy_score(y_true, oof_preds, num_classes=2) >= 0.85

    assert test_out is not None
    assert test_out.probabilities.shape == (2, 2)
    assert np.argmax(test_out.probabilities[0]) == 0
    assert np.argmax(test_out.probabilities[1]) == 1
