# Implementation Plan: Two-Level Multi-Expert Text Attribution & Classification Pipeline

## Phase 1: End-to-End Multi-Expert Pipeline (MVP) [checkpoint: e21fde2]

- [x] Task: Project Scaffold, Config & Core Data Contracts (368daf3)
    - [x] Create package scaffold (`pyproject.toml`, `.flake8`, `requirements.txt`, `requirements-dev.txt`, `configs/default_pipeline.yaml`, `src/kaggle_attribution/__init__.py`)
    - [x] Write failing unit tests (`tests/test_config_and_contracts.py`) for config loading/validation, probability/entropy math, and `balanced_accuracy_score`
    - [x] Implement `src/kaggle_attribution/config.py` and `src/kaggle_attribution/contracts.py` to pass tests and lint checks

- [x] Task: Strict OOF Alignment Engine, Feature Cache & Runtime Budget Manager (2f984b1)
    - [x] Write failing unit tests (`tests/test_oof_and_budget.py`) for deterministic stratified/grouped fold splits, OOF alignment verification, leakage rejection, disk feature caching, and 9-hour runtime budget tracking
    - [x] Implement `src/kaggle_attribution/oof.py` and `src/kaggle_attribution/budget.py` to pass tests and lint checks

- [x] Task: Worker A — Delexicalized Structural & Formatting Parser (73f6980)
    - [x] Write failing unit tests (`tests/test_worker_a.py`) verifying vocabulary stripping, POS/shape skeletonization, char n-grams, markdown/code quirk extraction, and fold-safe classifier training/prediction
    - [x] Implement `src/kaggle_attribution/workers/base.py` and `src/kaggle_attribution/workers/worker_a.py`

- [x] Task: Worker B — Multi-Proxy Token Log-Likelihood / Surprisal Scorer (cc1764b)
    - [x] Write failing unit tests (`tests/test_worker_b.py`) for surprisal/burstiness/rank feature computation, Markov n-gram backend, mocked OpenAI-compatible HTTP logprobs backend, optional HF CausalLM backend contract, and calibrated fold prediction
    - [x] Implement `src/kaggle_attribution/workers/worker_b.py`

- [x] Task: Worker C — Contrastive Discourse & Tone Transformer (bf7ca65)
    - [x] Write failing unit tests (`tests/test_worker_c.py`) for discourse/accommodating-tone feature extraction, contrastive prototype + logistic CPU backend, and Kaggle `DeBERTaLoraBackend` trainer/predictor contract
    - [x] Implement `src/kaggle_attribution/workers/worker_c.py`

- [x] Task: Worker D — Selective Intra-Lab Sibling Pairwise Tie-Breaker (6152b93)
    - [x] Write failing unit tests (`tests/test_worker_d.py`) confirming fold-isolated sibling pair training, selective gating ONLY on uncertain top-2 sibling predictions, and pairwise output formatting
    - [x] Implement `src/kaggle_attribution/workers/worker_d.py`

- [x] Task: Parallel Level-1 Orchestrator & Level-2 Metadata/Context-Aware Meta-Learner (8ab8719)
    - [x] Write failing unit tests (`tests/test_orchestrator_and_meta.py`) for concurrent Level-1 execution, GPU semaphore serialization, metadata injection (word count, punctuation density, JS divergence, entropy), gated/XGBoost Level-2 OOF stacking, and balanced-accuracy threshold optimization
    - [x] Implement `src/kaggle_attribution/orchestrator.py`, `src/kaggle_attribution/meta/features.py`, `src/kaggle_attribution/meta/synthesizer.py`, and `src/kaggle_attribution/meta/threshold_optimizer.py`

- [x] Task: End-to-End Pipeline, Synthetic Benchmark, CLI & Kaggle Runner (e21fde2)
    - [x] Write failing integration tests (`tests/test_pipeline_e2e.py`) for synthetic multi-class/code/sibling dataset generation, full `fit_cv` -> `predict` -> `submission.csv` export, cache reuse, and CLI execution
    - [x] Implement `src/kaggle_attribution/pipeline.py`, `scripts/run_kaggle_pipeline.py`, and `notebooks/kaggle_submission_template.py`

- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md) (e21fde2)
