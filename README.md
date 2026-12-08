# LLM Identifier: Two-Level Multi-Expert Text Attribution Pipeline

A modular, reproducible two-level stacked classification system engineered for Kaggle text attribution and AI-generated text detection under a strict **9-hour GPU runtime budget**, evaluated on **Balanced Accuracy**.

## Architecture

### Level 1: Parallel Expert Workers (`src/kaggle_attribution/workers/`)
1. **Worker A (`DelexicalizedParserWorker`)** — Vocabulary-independent syntactic parser ([`worker_a.py`](src/kaggle_attribution/workers/worker_a.py)) stripping content words into POS/morphological skeleton tokens, hashed character n-grams, markdown quirks, and structural formatting ratios.
2. **Worker B (`LikelihoodProxyWorker`)** — Multi-proxy token log-likelihood / surprisal, quantile, burstiness, and rank scorer ([`worker_b.py`](src/kaggle_attribution/workers/worker_b.py)) supporting local Hugging Face causal LMs (`HuggingFaceCausalLMBackend`), OpenAI-compatible logprobs HTTP APIs (`OpenAICompatibleLogprobsBackend`), and smoothed Markov n-gram models (`NGramLanguageModelBackend`) for fast CPU execution.
3. **Worker C (`ToneTransformerWorker`)** — Contrastive discourse & AI-tone classifier ([`worker_c.py`](src/kaggle_attribution/workers/worker_c.py)) supporting Kaggle GPU `DeBERTa-v3` + LoRA fine-tuning with SupCon contrastive loss (`DeBERTaLoraBackend`) and a CPU contrastive discourse classifier (`backend: "discourse"` via `DiscourseFeatureExtractor` and `ContrastiveToneHead`).
4. **Worker D (`IntraLabSpecialistWorker`)** — Selective pairwise sibling classifiers ([`worker_d.py`](src/kaggle_attribution/workers/worker_d.py)) trained strictly inside each fold and invoked **only** when primary Level-1 probabilities show uncertainty between configured sibling model pairs (e.g., `gemini_4` vs `gemini_3_8_flash`).

### Level 2: Context-Aware Synthesis (`src/kaggle_attribution/meta/`)
- **Metadata Injection (`MetaFeatureBuilder`)** — Stacks Level-1 logits/probabilities and Worker D tie-breaker adjustments with passage metadata (word count, punctuation density, code/markdown indicators, per-worker Shannon entropy, and Jensen-Shannon divergence).
- **Dynamic Routing Meta-Learner (`Level2Synthesizer`)** — Supports `XGBoostMetaLearner` (`xgboost.XGBClassifier` with class-balanced weighting) and `ContextRoutedMetaLearner` (context-gated mixture of experts with learned per-worker temperature scales), trained strictly on outer-fold OOF predictions.
- **Balanced-Accuracy Threshold Optimizer (`BalancedAccuracyOptimizer`)** — Tunes binary decision thresholds or bounded multi-class log-prior offsets out-of-fold to maximize macro-averaged recall (`balanced_accuracy_score`).

### Execution Guardrails
- **Strict OOF Alignment (`StratifiedFoldAssigner`, `OOFAlignmentValidator`)** — Shared deterministic stratified (and optional `group_id`-isolated) folds plus schema/shape/ID checks across every worker.
- **9-Hour Budget & Feature Cache (`RuntimeBudgetManager`, `FeatureCache`)** — Enforces stage allocations inside `32400s`, serializes GPU-heavy Level-1 tasks (`gpu_concurrency_limit: 1`) while running CPU/API workers concurrently, and caches worker outputs by config fingerprint.

## Quickstart (Local CPU)

```bash
# Install dev/test dependencies
python3 -m pip install -r requirements-dev.txt

# Run linter and test suite with coverage
python3 -m flake8 src tests scripts notebooks
pytest --cov=src --cov-report=term-missing

# Run synthetic 5-class end-to-end benchmark
python3 scripts/run_kaggle_pipeline.py benchmark \
  --config configs/default_pipeline.yaml \
  --output-dir artifacts/benchmark
```

## Running on Kaggle GPU

1. Install full dependencies from `requirements.txt` (`peft`, `accelerate`, `transformers`, `xgboost`, `torch`) or attach offline wheels if Internet is disabled.
2. Copy the repository into `/kaggle/working/` (so `/kaggle/working/src` exists) or adjust `REPO_SRC` in `notebooks/kaggle_submission_template.py`.
3. Update `class_names`, `sibling_pairs`, dataset CSV paths, and model IDs/local Kaggle dataset paths in `notebooks/kaggle_submission_template.py` (or create a GPU YAML config with `worker_b.backend: huggingface`, `worker_c.backend: deberta_lora`, and `meta.backend: xgboost` for `scripts/run_kaggle_pipeline.py run`).
4. Run to generate `submission.csv`, `evaluation_report.json`, and resumable `.cache/` checkpoints.

## Project Structure

```text
├── configs/default_pipeline.yaml          # Default pipeline & budget configuration
├── notebooks/kaggle_submission_template.py # Kaggle GPU notebook runner (# %% cells)
├── scripts/run_kaggle_pipeline.py         # CLI entrypoint (run / benchmark)
├── src/kaggle_attribution/
│   ├── budget.py                          # 9-hour runtime budget & stage tracker
│   ├── config.py                          # Dataclass schema & YAML validator
│   ├── contracts.py                       # Data contracts, entropy/JSD, balanced accuracy
│   ├── oof.py                             # Stratified/grouped folds, OOF validator, disk cache
│   ├── orchestrator.py                    # Concurrent Level-1 runner & Worker D gating
│   ├── pipeline.py                        # End-to-end AttributionPipeline & CSV I/O
│   ├── workers/                           # Workers A, B, C, D + shared classifier base
│   └── meta/                              # Metadata injection, meta-learners, threshold optimizer
└── tests/                                 # Unit & E2E integration tests
```
