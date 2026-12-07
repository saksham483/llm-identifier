"""CLI entrypoint for training, evaluation, and Kaggle submission."""

import argparse
from dataclasses import asdict
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kaggle_attribution.config import load_pipeline_config  # noqa: E402
from kaggle_attribution.pipeline import AttributionPipeline  # noqa: E402
from kaggle_attribution.pipeline import (  # noqa: E402
    generate_synthetic_dataset,
)
from kaggle_attribution.pipeline import load_passages_csv  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for run and benchmark commands."""
    parser = argparse.ArgumentParser(
        description="Run the two-level multi-expert Kaggle attribution flow."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run CV training and test inference.")
    run_p.add_argument("--config", required=True, help="Path to YAML config.")
    run_p.add_argument("--train-csv", required=True, help="Train CSV path.")
    run_p.add_argument("--test-csv", default=None, help="Optional test CSV.")
    run_p.add_argument(
        "--output-dir", default=None, help="Override output directory."
    )

    bench_p = sub.add_parser(
        "benchmark", help="Run synthetic 5-class benchmark end to end."
    )
    bench_p.add_argument("--config", required=True, help="Path to YAML config.")
    bench_p.add_argument(
        "--output-dir", default=None, help="Override output directory."
    )
    bench_p.add_argument("--n-train", type=int, default=120)
    bench_p.add_argument("--n-test", type=int, default=30)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Execute CLI subcommand and emit JSON evaluation summary."""
    args = build_parser().parse_args(argv)
    cfg = load_pipeline_config(args.config)
    if args.output_dir:
        out_dir = Path(args.output_dir)
        cfg = replace(
            cfg,
            output_dir=str(out_dir),
            cache_dir=str(out_dir / ".cache"),
        )

    if args.command == "benchmark":
        train_samples, test_samples, _ = generate_synthetic_dataset(
            n_train=args.n_train, n_test=args.n_test, seed=cfg.seed
        )
    else:
        train_samples = load_passages_csv(
            args.train_csv,
            id_column=cfg.id_column,
            text_column=cfg.text_column,
            label_column=cfg.label_column,
            label_to_index=cfg.label_to_index,
            group_column=cfg.group_column,
        )
        test_samples = (
            load_passages_csv(
                args.test_csv,
                id_column=cfg.id_column,
                text_column=cfg.text_column,
            )
            if args.test_csv
            else None
        )

    result = AttributionPipeline(cfg).run(train_samples, test_samples)
    print(json.dumps(asdict(result.report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
