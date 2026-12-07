# Technology Stack

## Core Language & Runtime
- **Language:** Python 3.12 (compatible with Kaggle Python 3.10–3.12 runtimes)
- **Packaging & Config:** Standard library `dataclasses`, `json`, `argparse`, and `PyYAML`

## Machine Learning & NLP Stack
- **Numerical & Array Processing:** `numpy`, `scipy`
- **Tabular / Meta-Learning & Evaluation:** `scikit-learn` (StratifiedKFold, balanced accuracy, metrics), `xgboost` (Level-2 GBDT meta-learner), `pandas`
- **Level-1 Delexicalized Parser (Worker A):** Python `re`, character n-gram & markdown feature extractors (with optional `spacy`/`nltk` POS tagger and deterministic lightweight fallback)
- **Level-1 Neural / Proxy Models (Workers B, C, D):** `torch`, `transformers`, `peft` (LoRA), `accelerate`, plus `requests` for optional external proxy inference APIs

## Concurrency & Execution
- **Parallel Orchestration:** `concurrent.futures` (`ThreadPoolExecutor` / `ProcessPoolExecutor`) for concurrent Level-1 worker execution and batched inference

## Testing & Code Quality (Local & CI)
- **Test Runner:** `pytest` + `pytest-cov` (>80% coverage target)
- **Linting & Style:** `flake8`, adhering to Google Python Style Guide (`conductor/code_styleguides/python.md`)
- **Hardware Separation:** Local development runs unit and synthetic-dataset integration tests on CPU; full training/inference targets Kaggle GPU (9-hour runtime budget).
