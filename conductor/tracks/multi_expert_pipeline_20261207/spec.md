# Specification: Two-Level Multi-Expert Text Attribution & Classification Pipeline

## Overview
Build a complete, modular Python package (`kaggle_attribution`) and Kaggle execution pipeline for multi-class text attribution (Human + multiple LLM families, including intra-lab sibling models) optimized for Kaggle's 9-hour GPU runtime limit and evaluated on **Balanced Accuracy**.

## Functional Requirements

### 1. Configuration, Data Contracts & Strict OOF Alignment
- Typed YAML-backed configuration covering class names, sibling model pairs, fold count, worker backends, Level-2 meta-learner settings, and runtime budget limits.
- Uniform data contracts (`PassageSample`, `WorkerOutput`, `Level1Bundle`, `MetaPrediction`, `EvaluationReport`).
- Deterministic stratified K-fold splitting (supporting optional `group_id` isolation) and an `OOFAlignmentValidator` that verifies sample ordering, fold alignment, probability/logit shapes `(N, C)`, and absence of leakage or NaN/Inf values.
- Disk feature/OOF cache (`FeatureCache`) keyed by configuration fingerprint and fold index.

### 2. Level-1 Expert Workers
- **Worker A (`DelexicalizedParserWorker`)**: Vocabulary-independent delexicalizer (POS/shape skeleton tokens, character n-grams, markdown/formatting/code regex features) + regularized multinomial classifier.
- **Worker B (`LikelihoodProxyWorker`)**: Multi-proxy token log-likelihood / surprisal / rank / burstiness feature extractor + calibrated classifier. Must support:
  - `HuggingFaceCausalLMBackend` (`torch` + `transformers`) for Kaggle GPU batch scoring,
  - `OpenAICompatibleLogprobsBackend` (`requests`) for API proxy scoring, and
  - `NGramLanguageModelBackend` (pure Python/NumPy smoothed Markov LM) for fast CPU execution and tests.
- **Worker C (`ToneTransformerWorker`)**: Semantic discourse & AI-tone classifier supporting:
  - `DeBERTaLoraBackend` (`torch` + `transformers` + `peft` LoRA with optional contrastive SupCon loss) for Kaggle GPU, and
  - `ContrastiveDiscourseBackend` (discourse markers, transition/accommodating-phrase embeddings + contrastive prototype & logistic head) for CPU tests.
- **Worker D (`IntraLabSpecialistWorker`)**: Pairwise binary tie-breaker classifiers trained per configured sibling pair `(class_a, class_b)` on fold-filtered samples, selectively invoked ONLY when primary Level-1 probabilities show uncertainty (`top2_margin < margin_threshold` or `pair_entropy > entropy_threshold`).

### 3. Parallel Orchestrator & 9-Hour Runtime Budget Manager
- Concurrent execution of primary Level-1 workers via `concurrent.futures`, with configurable GPU concurrency guard to prevent OOM on single-GPU Kaggle instances.
- `RuntimeBudgetManager` enforcing stage deadlines within the 9-hour (32,400s) ceiling and assigning tiered compute/thinking profiles (`low` for Level-1 workers, `xhigh` reserved for Level-2 meta-synthesis).

### 4. Level-2 Context-Aware Meta-Learner & Balanced-Accuracy Optimizer
- **Metadata Injection (`MetaFeatureBuilder`)**: Computes word count, character length, punctuation density, code/markdown indicators, per-worker Shannon entropy, ensemble entropy, Jensen-Shannon inter-worker divergence, top-2 margin, and context-routing interaction features.
- **Meta-Learner (`Level2Synthesizer`)**: Supports `XGBoostMetaLearner` (`xgboost.XGBClassifier` with sample weighting & dynamic feature importance) and built-in `ContextRoutedMetaLearner` (pure NumPy/SciPy gated mixture-of-experts + regularized stacker), trained strictly on outer-fold OOF predictions, plus optional high-reasoning boundary arbitration.
- **Threshold Optimization (`BalancedAccuracyOptimizer`)**: Optimizes binary threshold or multi-class log-prior offsets out-of-fold to maximize `balanced_accuracy_score`.

### 5. End-to-End CLI, Kaggle Notebook Runner & Synthetic Benchmark
- `AttributionPipeline` orchestrating `fit_cv`, `predict`, evaluation diagnostics, and `submission.csv` export.
- `scripts/run_kaggle_pipeline.py` CLI and `notebooks/kaggle_submission_template.py` Kaggle runner.
- `generate_synthetic_dataset` utility for immediate local verification across Human prose, AI prose, code snippets, and sibling-model styles.

## Non-Functional Requirements
- **Zero Leakage**: All Level-1, Worker D, Level-2, and threshold optimizations strictly respect shared CV fold boundaries.
- **Offline Testability**: Full unit and integration test suite runs cleanly on local CPU (`numpy`, `scipy`, `pytest`) without requiring GPU, Hugging Face downloads, or network access.
- **Code Quality**: Compliant with Google Python Style Guide (`conductor/code_styleguides/python.md`), `flake8` clean, and >80% line test coverage.

## Acceptance Criteria
- `pytest --cov=src --cov-report=term-missing` passes with >80% coverage across `src/kaggle_attribution`.
- `python3 -m flake8 src tests scripts` reports zero errors.
- Running the end-to-end CLI benchmark (`python3 scripts/run_kaggle_pipeline.py benchmark ...`) completes on synthetic data, prints per-worker and Level-2 OOF balanced accuracy, verifies strict OOF alignment, and writes a valid `submission.csv`.

## Out of Scope
- Downloading proprietary competition datasets or external model weights during local unit testing.
- Submitting directly to Kaggle via Kaggle API credentials.
