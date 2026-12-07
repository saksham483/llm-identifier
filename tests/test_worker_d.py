import numpy as np

from kaggle_attribution.config import SiblingPairConfig
from kaggle_attribution.config import WorkerDConfig
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.oof import StratifiedFoldAssigner
from kaggle_attribution.workers.worker_d import IntraLabSpecialistWorker


def _make_sibling_dataset() -> tuple[
    list[PassageSample], np.ndarray, np.ndarray
]:
    # Classes: 0=human, 1=gemini_4, 2=gemini_3_8_flash
    samples: list[PassageSample] = []
    for i in range(30):
        mod = i % 3
        if mod == 0:
            text = f"hey i walked outside near park {i} today lol"
        elif mod == 1:
            text = (
                f"### Section {i}\n"
                "- **Analysis**: Detailed rationale; precise breakdown.\n"
                "- **Verification**: Explicit steps:\n"
                "  1. Check edge cases (a, b).\n"
            )
        else:
            text = (
                f"Here is item {i} — quick bullet list:\n"
                "* Fast summary - point one\n"
                "* Quick note - point two\n"
            )
        samples.append(PassageSample(f"s{i}", text, label=mod))

    folds = StratifiedFoldAssigner(n_folds=3, seed=42).assign(samples)
    # Primary probs: certain on human (0), uncertain between sibling 1 & 2
    primary_probs = np.zeros((30, 3), dtype=np.float64)
    for idx, sample in enumerate(samples):
        if sample.label == 0:
            primary_probs[idx] = [0.92, 0.04, 0.04]
        else:
            primary_probs[idx] = [0.06, 0.48, 0.46]
    return samples, folds, primary_probs


def test_worker_d_activates_only_on_uncertain_sibling_rows() -> None:
    samples, folds, primary_probs = _make_sibling_dataset()
    pair_cfg = SiblingPairConfig(
        label_a="gemini_4",
        label_b="gemini_3_8_flash",
        margin_threshold=0.20,
        entropy_threshold=0.70,
    )
    label_to_index = {"human": 0, "gemini_4": 1, "gemini_3_8_flash": 2}
    worker = IntraLabSpecialistWorker(
        config=WorkerDConfig(min_pair_samples=4, l2_reg=0.5),
        sibling_pairs=[pair_cfg],
        label_to_index=label_to_index,
    )

    test_samples = [
        PassageSample("th", "went outside for a walk lol"),
        PassageSample(
            "tg4",
            "### Section 99\n- **Analysis**: Detailed rationale; precise.\n",
        ),
        PassageSample(
            "tgf",
            "Here is item 99 — quick bullet list:\n* Fast summary - one\n",
        ),
    ]
    test_primary = np.array(
        [
            [0.90, 0.05, 0.05],  # confident human -> NOT activated
            [0.04, 0.49, 0.47],  # uncertain sibling -> activated
            [0.04, 0.47, 0.49],  # uncertain sibling -> activated
        ]
    )

    oof_d, test_d = worker.fit_and_predict_oof(
        train_samples=samples,
        fold_assignments=folds,
        primary_oof_probs=primary_probs,
        test_samples=test_samples,
        primary_test_probs=test_primary,
    )

    assert oof_d.pair_probabilities.shape == (30, 1)
    assert oof_d.activation_mask.shape == (30, 1)
    assert oof_d.logit_adjustments.shape == (30, 3)

    # Human rows must NOT activate Worker D
    human_rows = [i for i, s in enumerate(samples) if s.label == 0]
    sib_rows = [i for i, s in enumerate(samples) if s.label in {1, 2}]
    assert not np.any(oof_d.activation_mask[human_rows, 0])
    assert np.all(oof_d.activation_mask[sib_rows, 0])
    assert np.allclose(oof_d.pair_probabilities[human_rows, 0], 0.5)
    assert np.allclose(oof_d.logit_adjustments[human_rows], 0.0)

    # Verify sibling tie-breaking accuracy on activated OOF sibling rows
    sib_preds = [
        1 if oof_d.pair_probabilities[i, 0] >= 0.5 else 2 for i in sib_rows
    ]
    sib_true = [samples[i].label for i in sib_rows]
    acc = sum(int(p == y) for p, y in zip(sib_preds, sib_true)) / len(sib_rows)
    assert acc >= 0.85

    assert test_d is not None
    assert test_d.activation_mask[:, 0].tolist() == [False, True, True]
    assert test_d.pair_probabilities[1, 0] > 0.5  # gemini_4
    assert test_d.pair_probabilities[2, 0] < 0.5  # gemini_3_8_flash


def test_worker_d_handles_empty_pairs_or_insufficient_samples() -> None:
    samples = [
        PassageSample(f"x{i}", f"text {i}", label=i % 2) for i in range(6)
    ]
    folds = np.array([0, 0, 1, 1, 2, 2])
    primary = np.full((6, 2), 0.5)
    worker_empty = IntraLabSpecialistWorker(
        config=WorkerDConfig(),
        sibling_pairs=[],
        label_to_index={"a": 0, "b": 1},
    )
    oof_empty, _ = worker_empty.fit_and_predict_oof(samples, folds, primary)
    assert oof_empty.pair_probabilities.shape == (6, 0)
    assert oof_empty.activation_mask.shape == (6, 0)
    assert oof_empty.logit_adjustments.shape == (6, 2)

    worker_min = IntraLabSpecialistWorker(
        config=WorkerDConfig(min_pair_samples=100),
        sibling_pairs=[SiblingPairConfig("a", "b")],
        label_to_index={"a": 0, "b": 1},
    )
    oof_min, _ = worker_min.fit_and_predict_oof(samples, folds, primary)
    assert not np.any(oof_min.activation_mask)
    assert np.allclose(oof_min.pair_probabilities, 0.5)
