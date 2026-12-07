"""End-to-end training, evaluation, CSV I/O, and Kaggle submission pipeline."""

import csv
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kaggle_attribution.budget import RuntimeBudgetManager
from kaggle_attribution.config import PipelineConfig
from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import confusion_matrix
from kaggle_attribution.contracts import EvaluationReport
from kaggle_attribution.contracts import Level1Bundle
from kaggle_attribution.contracts import MetaPrediction
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import per_class_recall
from kaggle_attribution.meta.synthesizer import Level2Synthesizer
from kaggle_attribution.meta.threshold_optimizer import (
    BalancedAccuracyOptimizer,
)
from kaggle_attribution.oof import StratifiedFoldAssigner
from kaggle_attribution.orchestrator import ParallelLevel1Orchestrator


csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


@dataclass
class PipelineResult:
    """Complete output from an end-to-end AttributionPipeline execution."""

    oof_prediction: MetaPrediction
    test_prediction: Optional[MetaPrediction]
    report: EvaluationReport
    oof_bundle: Level1Bundle


def load_passages_csv(
    csv_path: str | Path,
    id_column: str = "id",
    text_column: str = "text",
    label_column: Optional[str] = None,
    label_to_index: Optional[Dict[str, int]] = None,
    group_column: Optional[str] = None,
) -> List[PassageSample]:
    """Load passages from a CSV file into PassageSample objects.

    Args:
        csv_path: Path to CSV file.
        id_column: Column name for sample identifiers.
        text_column: Column name for passage text.
        label_column: Optional label column name (omit for unlabeled test CSV).
        label_to_index: Optional mapping from string class name to int index.
        group_column: Optional grouping column name for grouped CV splits.

    Returns:
        List of PassageSample objects.
    """
    path = Path(csv_path)
    samples: List[PassageSample] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            lbl: Optional[int] = None
            if label_column and label_column in row and row[label_column] != "":
                raw_lbl = row[label_column].strip()
                if label_to_index and raw_lbl in label_to_index:
                    lbl = label_to_index[raw_lbl]
                else:
                    lbl = int(raw_lbl)
            grp = row.get(group_column) if group_column else None
            samples.append(
                PassageSample(
                    sample_id=str(row[id_column]),
                    text=str(row[text_column]),
                    label=lbl,
                    group_id=str(grp) if grp else None,
                )
            )
    return samples


def write_submission_csv(
    output_path: str | Path,
    prediction: MetaPrediction,
    id_column: str = "id",
    label_column: str = "label",
    class_names: Optional[Sequence[str]] = None,
) -> Path:
    """Write Kaggle-ready submission CSV with predicted labels & class probs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    prob_cols = [
        f"prob_{name}"
        for name in (
            class_names
            if class_names is not None
            else [str(i) for i in range(prediction.raw_probabilities.shape[1])]
        )
    ]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([id_column, label_column] + prob_cols)
        for idx, sample_id in enumerate(prediction.sample_ids):
            probs = [f"{p:.6f}" for p in prediction.adjusted_probabilities[idx]]
            writer.writerow(
                [sample_id, prediction.predicted_labels[idx]] + probs
            )
    return out


def _render_synthetic_passage(cls_idx: int, sample_idx: int) -> str:
    if cls_idx == 0:
        if sample_idx % 4 == 0:
            return (
                f"def quick_fix_{sample_idx}(vals):\n"
                f"    return [v + 1 for v in vals if v != 0];\n"
            )
        return (
            f"honestly i kinda forgot about item {sample_idx}, "
            "grabbed coffee outside and checked later lol."
        )
    if cls_idx == 1:
        return (
            f"Certainly! Here is a comprehensive breakdown for {sample_idx}. "
            "Furthermore, it is important to note the nuanced paradigm."
        )
    if cls_idx == 2:
        return (
            f"To thoughtfully explore case {sample_idx}, we should consider "
            "several subtle tensions on the one hand while balancing clarity."
        )
    if cls_idx == 3:
        return (
            f"### Analysis {sample_idx}\n"
            "- **Primary Step**: Structured evaluation; verify invariants.\n"
            "- **Follow-up**: Explicit checklist:\n"
            "  1. Validate edge conditions (alpha, beta).\n"
        )
    return (
        f"Here is summary {sample_idx} — concise outline:\n"
        "* Fast pass - core point one\n"
        "* Quick check - core point two\n"
    )


def generate_synthetic_dataset(
    n_train: int = 120,
    n_test: int = 30,
    seed: int = 42,
) -> Tuple[List[PassageSample], List[PassageSample], np.ndarray]:
    """Generate an imbalanced 5-class synthetic benchmark with sibling pairs."""
    rng = np.random.default_rng(seed)
    probs = np.array([0.30, 0.25, 0.17, 0.14, 0.14], dtype=np.float64)

    def _build_split(
        count: int, prefix: str
    ) -> Tuple[List[PassageSample], np.ndarray]:
        base = list(range(5)) * max(count // 5, 1)
        labels = np.array(
            [
                base[i] if i < 25 else int(rng.choice(5, p=probs))
                for i in range(count)
            ],
            dtype=np.int64,
        )
        rng.shuffle(labels)
        items = [
            PassageSample(
                sample_id=f"{prefix}_{idx}",
                text=_render_synthetic_passage(int(labels[idx]), idx),
                label=int(labels[idx]) if prefix == "train" else None,
            )
            for idx in range(count)
        ]
        return items, labels

    train_samples, _ = _build_split(n_train, "train")
    test_samples, test_true = _build_split(n_test, "test")
    return train_samples, test_samples, test_true


class AttributionPipeline:
    """Orchestrates full Level-1 OOF, Level-2 synthesis, and submission."""

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize pipeline components from validated config."""
        self.config = config
        self.budget = RuntimeBudgetManager(config.runtime_budget)
        self.fold_assigner = StratifiedFoldAssigner(
            n_folds=config.n_folds, seed=config.seed
        )
        self.orchestrator = ParallelLevel1Orchestrator(
            config=config, budget_manager=self.budget
        )
        self.synthesizer = Level2Synthesizer(config)
        self.optimizer = BalancedAccuracyOptimizer(
            num_classes=config.num_classes
        )

    def _build_report(
        self,
        labels: np.ndarray,
        oof_bundle: Level1Bundle,
        meta_raw_probs: np.ndarray,
        oof_preds: np.ndarray,
        offsets: np.ndarray,
    ) -> EvaluationReport:
        num_c = self.config.num_classes
        worker_bacc: Dict[str, float] = {}
        for name, out in sorted(oof_bundle.worker_outputs.items()):
            worker_bacc[name] = balanced_accuracy_score(
                labels, np.argmax(out.probabilities, axis=1), num_c
            )

        raw_bacc = balanced_accuracy_score(
            labels, np.argmax(meta_raw_probs, axis=1), num_c
        )
        tuned_bacc = balanced_accuracy_score(labels, oof_preds, num_c)
        cm = confusion_matrix(labels, oof_preds, num_c).tolist()
        recalls = per_class_recall(labels, oof_preds, num_c)
        recall_map = {
            name: float(recalls[idx])
            for idx, name in enumerate(self.config.class_names)
        }

        act_rates: Dict[str, float] = {}
        if oof_bundle.worker_d_output is not None:
            wd = oof_bundle.worker_d_output
            for idx, pair_name in enumerate(wd.pair_names):
                act_rates[pair_name] = float(
                    np.mean(wd.activation_mask[:, idx])
                )

        return EvaluationReport(
            worker_balanced_accuracy=worker_bacc,
            meta_raw_balanced_accuracy=raw_bacc,
            meta_tuned_balanced_accuracy=tuned_bacc,
            confusion_matrix=cm,
            per_class_recall=recall_map,
            thresholds=[float(v) for v in offsets],
            stage_timings=dict(self.budget.stage_timings),
            worker_d_activation_rates=act_rates,
        )

    def run(
        self,
        train_samples: Sequence[PassageSample],
        test_samples: Optional[Sequence[PassageSample]] = None,
        write_outputs: bool = True,
    ) -> PipelineResult:
        """Execute full CV training, OOF validation, and test prediction."""
        folds = self.fold_assigner.assign(train_samples)
        oof_bundle, test_bundle = self.orchestrator.run(
            train_samples=train_samples,
            fold_assignments=folds,
            test_samples=test_samples,
        )

        with self.budget.track_stage("level2"):
            oof_meta_probs, test_meta_probs = (
                self.synthesizer.fit_and_predict_oof(
                    train_samples=train_samples,
                    oof_bundle=oof_bundle,
                    fold_assignments=folds,
                    test_samples=test_samples,
                    test_bundle=test_bundle,
                )
            )
            assert oof_bundle.labels is not None
            labels = oof_bundle.labels
            if self.config.meta.optimize_thresholds_oof:
                oof_preds, oof_adj, final_offsets = (
                    self.optimizer.optimize_and_predict_oof(
                        oof_meta_probs, labels, folds
                    )
                )
            else:
                final_offsets = np.zeros(
                    self.config.num_classes, dtype=np.float64
                )
                oof_preds, oof_adj = self.optimizer.apply_offsets(
                    oof_meta_probs, final_offsets
                )

        oof_prediction = MetaPrediction(
            sample_ids=[s.sample_id for s in train_samples],
            raw_probabilities=oof_meta_probs,
            adjusted_probabilities=oof_adj,
            predicted_indices=oof_preds,
            predicted_labels=[self.config.class_names[i] for i in oof_preds],
            thresholds=final_offsets,
        )

        test_prediction: Optional[MetaPrediction] = None
        if test_samples is not None and test_meta_probs is not None:
            te_preds, te_adj = self.optimizer.apply_offsets(
                test_meta_probs, final_offsets
            )
            test_prediction = MetaPrediction(
                sample_ids=[s.sample_id for s in test_samples],
                raw_probabilities=test_meta_probs,
                adjusted_probabilities=te_adj,
                predicted_indices=te_preds,
                predicted_labels=[
                    self.config.class_names[i] for i in te_preds
                ],
                thresholds=final_offsets,
            )

        self.budget.check_budget(strict=False)
        report = self._build_report(
            labels, oof_bundle, oof_meta_probs, oof_preds, final_offsets
        )

        if write_outputs:
            out_dir = Path(self.config.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "evaluation_report.json").write_text(
                __import__("json").dumps(asdict(report), indent=2),
                encoding="utf-8",
            )
            if test_prediction is not None:
                write_submission_csv(
                    out_dir / "submission.csv",
                    test_prediction,
                    id_column=self.config.id_column,
                    label_column=self.config.label_column,
                    class_names=self.config.class_names,
                )

        return PipelineResult(
            oof_prediction=oof_prediction,
            test_prediction=test_prediction,
            report=report,
            oof_bundle=oof_bundle,
        )
