"""Kaggle GPU Notebook template for two-level multi-expert attribution."""

# %% [markdown]
# # Multi-Expert Kaggle Text Attribution & Classification Pipeline
# Executes Workers A–D concurrently with strict OOF alignment, XGBoost
# Level-2 meta-synthesis, and Balanced-Accuracy threshold optimization
# inside Kaggle's 9-hour GPU limit.

# %%
from pathlib import Path
import sys

REPO_SRC = Path("/kaggle/working/src")
if not REPO_SRC.exists():
    REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from kaggle_attribution.config import config_from_dict  # noqa: E402
from kaggle_attribution.pipeline import AttributionPipeline  # noqa: E402
from kaggle_attribution.pipeline import load_passages_csv  # noqa: E402


def main() -> None:
    """Configure GPU backends and generate Kaggle submission.csv."""
    cfg = config_from_dict(
        {
            "seed": 42,
            "n_folds": 5,
            "class_names": [
                "human",
                "gpt_family",
                "claude_family",
                "gemini_4",
                "gemini_3_8_flash",
            ],
            "sibling_pairs": [
                {
                    "label_a": "gemini_4",
                    "label_b": "gemini_3_8_flash",
                    "margin_threshold": 0.22,
                    "entropy_threshold": 0.65,
                }
            ],
            "cache_dir": "/kaggle/working/.cache",
            "output_dir": "/kaggle/working",
            "runtime_budget": {
                "max_runtime_seconds": 32400,
                "level1_thinking_budget": "low",
                "level2_thinking_budget": "xhigh",
                "gpu_concurrency_limit": 1,
            },
            "worker_b": {
                "backend": "huggingface",
                "proxy_models": [
                    {"name": "qwen_0_5b", "model_id": "Qwen/Qwen2.5-0.5B"},
                    {"name": "gemma_2b", "model_id": "google/gemma-2-2b"},
                ],
                "batch_size": 8,
            },
            "worker_c": {
                "backend": "deberta_lora",
                "model_name": "microsoft/deberta-v3-small",
                "use_lora": True,
                "epochs": 2,
                "contrastive_weight": 0.25,
            },
            "meta": {"backend": "xgboost", "optimize_thresholds_oof": True},
        }
    )

    train_csv = Path("/kaggle/input/competition/train.csv")
    test_csv = Path("/kaggle/input/competition/test.csv")
    train_samples = load_passages_csv(
        train_csv,
        id_column=cfg.id_column,
        text_column=cfg.text_column,
        label_column=cfg.label_column,
        label_to_index=cfg.label_to_index,
    )
    test_samples = load_passages_csv(
        test_csv, id_column=cfg.id_column, text_column=cfg.text_column
    )
    result = AttributionPipeline(cfg).run(train_samples, test_samples)
    print(
        f"OOF Balanced Accuracy (tuned): "
        f"{result.report.meta_tuned_balanced_accuracy:.4f}"
    )


if __name__ == "__main__":
    main()
