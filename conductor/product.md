# Product Definition: Kaggle Multi-Expert Text Attribution Pipeline

## Vision
Build a reproducible, modular, two-level stacked text classification and attribution system engineered for Kaggle competitions under a strict 9-hour GPU runtime budget. The system combines complementary structural, likelihood, semantic-tone, and intra-lab tie-breaking experts at Level 1 with a context-aware meta-learner and balanced-accuracy threshold optimizer at Level 2.

## Target Users & Use Cases
- **Kaggle Competitors & ML Engineers:** Training, validating (strict out-of-fold), and running inference for AI-generated text detection and multi-model attribution tasks.
- **Automated Evaluation / Submission Pipelines:** Generating calibrated class probabilities and balanced-accuracy-optimal discrete predictions within Kaggle notebook/GPU time limits.

## Core Architecture & Features

### Level 1: Parallel Expert Workers
1. **Worker A — Delexicalized Parser:** Extracts vocabulary-independent structural signals—POS-tag patterns, character n-grams, markdown/formatting quirks, and rigid syntactic rules—via lightweight regex/parser routines.
2. **Worker B — Likelihood Proxy:** Computes token-level log-likelihood (surprisal) features across open-weight proxy language models (via local GPU batch inference or configured API endpoints) to capture alignment with model training distributions and decoding behavior.
3. **Worker C — Tone Transformer:** Runs a contrastively disentangled encoder (e.g., DeBERTa-v3) or LoRA-adapted LLM classifier targeting high-level discourse markers ("AI tone", transition patterns, accommodating phrasing).
4. **Worker D — Intra-Lab Specialist:** Trains and selectively invokes pairwise tie-breaker classifiers exclusively when primary Level-1 predictions exhibit uncertainty between closely related sibling model families.

### Level 2: Context-Aware Synthesis (Meta-Learner)
1. **Metadata Injection:** Concatenates Level-1 prediction vectors/logits with passage metadata (word count, punctuation density, inter-worker entropy/disagreement, and domain cues such as code vs. prose).
2. **Dynamic Routing & Meta-Learning:** Uses a context-aware meta-learner (e.g., XGBoost) and optional reasoning-tier weighting rules to dynamically trust the most reliable experts per passage profile.
3. **Threshold Optimization:** Optimizes decision thresholds directly on out-of-fold meta-predictions to maximize **Balanced Accuracy** under class imbalance.

### Execution & Validation Constraints
- **Strict Out-of-Fold (OOF) Alignment:** Shared fold indices across all Level-1 workers so Level-2 trains exclusively on leak-free OOF predictions.
- **9-Hour GPU Runtime Budget:** Parallel/concurrent execution, cached Level-1 features, batched inference, and tiered compute allocation (lightweight/fast Level-1 throughput, full precision reserved for Level-2 meta-decision).
