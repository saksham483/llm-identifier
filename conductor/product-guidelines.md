# Product Guidelines

## Engineering Principles
1. **Zero Data Leakage:** All cross-validation splits must be deterministic and shared across Workers A–D and Level-2 synthesis. Threshold optimization must be evaluated via nested or out-of-fold validation.
2. **Modular Worker Contracts:** Every Level-1 worker implements a uniform interface returning calibrated probability vectors/logits, uncertainty/entropy metadata, and runtime telemetry.
3. **Offline-Testable & Kaggle-Ready:** All components must support lightweight/mocked backends so unit and integration tests run rapidly on CPU without GPU or network access, while supporting full PyTorch/Transformers/API backends on Kaggle GPU environments.
4. **Runtime-Budget First:** Track per-stage wall-clock latency, support intermediate OOF/feature checkpointing to disk, and fail fast if configuration exceeds runtime or schema invariants.
5. **Diagnostic Transparency:** Emit structured validation reports including per-worker OOF Balanced Accuracy, confusion matrices, entropy distributions, and tuned threshold summaries.
