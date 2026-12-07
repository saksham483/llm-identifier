import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from kaggle_attribution.config import config_from_dict
from kaggle_attribution.pipeline import AttributionPipeline
from kaggle_attribution.pipeline import generate_synthetic_dataset
from kaggle_attribution.pipeline import load_passages_csv


def test_end_to_end_pipeline_csv_and_submission(tmp_path: Path) -> None:
    train_samples, test_samples, test_true = generate_synthetic_dataset(
        n_train=100, n_test=25, seed=42
    )
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    class_names = [
        "human",
        "gpt_family",
        "claude_family",
        "gemini_4",
        "gemini_3_8_flash",
    ]
    with train_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "label"])
        for s in train_samples:
            assert s.label is not None
            writer.writerow([s.sample_id, s.text, class_names[s.label]])

    with test_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text"])
        for s in test_samples:
            writer.writerow([s.sample_id, s.text])

    cfg = config_from_dict(
        {
            "n_folds": 3,
            "class_names": class_names,
            "sibling_pairs": [
                {
                    "label_a": "gemini_4",
                    "label_b": "gemini_3_8_flash",
                    "margin_threshold": 0.30,
                    "entropy_threshold": 0.60,
                }
            ],
            "cache_dir": str(tmp_path / "cache"),
            "output_dir": str(tmp_path / "out"),
            "worker_a": {"hash_dim": 128},
            "worker_b": {
                "backend": "ngram",
                "proxy_models": [
                    {"name": "p0", "model_id": "m0"},
                    {"name": "p1", "model_id": "m1"},
                ],
            },
            "worker_c": {"backend": "discourse"},
            "worker_d": {"min_pair_samples": 4},
            "meta": {"backend": "context_routed"},
        }
    )

    loaded_train = load_passages_csv(
        train_csv,
        id_column="id",
        text_column="text",
        label_column="label",
        label_to_index=cfg.label_to_index,
    )
    loaded_test = load_passages_csv(
        test_csv, id_column="id", text_column="text"
    )
    pipeline = AttributionPipeline(cfg)
    result = pipeline.run(loaded_train, loaded_test)

    assert result.report.meta_tuned_balanced_accuracy >= 0.70
    assert result.test_prediction is not None
    assert len(result.test_prediction.predicted_labels) == len(test_true)

    sub_path = tmp_path / "out" / "submission.csv"
    report_path = tmp_path / "out" / "evaluation_report.json"
    assert sub_path.exists()
    assert report_path.exists()

    with sub_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 25
    assert set(rows[0].keys()) >= {"id", "label"}
    report_json = json.loads(report_path.read_text(encoding="utf-8"))
    assert "meta_tuned_balanced_accuracy" in report_json
    assert len(np.unique(result.test_prediction.predicted_indices)) >= 3


def test_cli_benchmark_command(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    cmd = [
        sys.executable,
        "scripts/run_kaggle_pipeline.py",
        "benchmark",
        "--config",
        "configs/default_pipeline.yaml",
        "--output-dir",
        str(out_dir),
        "--n-train",
        "60",
        "--n-test",
        "20",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "submission.csv").exists()
    assert (out_dir / "evaluation_report.json").exists()
    payload = json.loads(proc.stdout)
    assert payload["meta_tuned_balanced_accuracy"] >= 0.60
