"""Configuration schema, YAML loading, and validation."""

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass(frozen=True)
class SiblingPairConfig:
    """Configuration for an intra-lab sibling model pair.

    Attributes:
        label_a: First sibling class name.
        label_b: Second sibling class name.
        margin_threshold: Max top-2 probability margin to trigger tie-breaker.
        entropy_threshold: Min pairwise entropy to trigger tie-breaker.
    """

    label_a: str
    label_b: str
    margin_threshold: float = 0.22
    entropy_threshold: float = 0.65


@dataclass(frozen=True)
class RuntimeBudgetConfig:
    """Kaggle 9-hour runtime budget and tiered compute configuration.

    Attributes:
        max_runtime_seconds: Total allowed wall-clock runtime (32400 = 9h).
        level1_share: Fraction of runtime allocated to Level-1 primary workers.
        worker_d_share: Fraction allocated to Worker D tie-breakers.
        level2_share: Fraction reserved for Level-2 synthesis & optimization.
        level1_thinking_budget: Reasoning tier hint for Level-1 workers.
        level2_thinking_budget: Reasoning tier hint for Level-2 meta-decision.
        max_parallel_workers: Max concurrent Level-1 worker threads.
        gpu_concurrency_limit: Max concurrent GPU-heavy workers (prevents OOM).
    """

    max_runtime_seconds: float = 32400.0
    level1_share: float = 0.78
    worker_d_share: float = 0.12
    level2_share: float = 0.10
    level1_thinking_budget: str = "low"
    level2_thinking_budget: str = "xhigh"
    max_parallel_workers: int = 3
    gpu_concurrency_limit: int = 1


@dataclass(frozen=True)
class WorkerAConfig:
    """Configuration for Worker A (Delexicalized Parser)."""

    enabled: bool = True
    min_char_ngram: int = 3
    max_char_ngram: int = 5
    hash_dim: int = 512
    l2_reg: float = 1.0


@dataclass(frozen=True)
class ProxyModelConfig:
    """Configuration for a single open-weight proxy model in Worker B."""

    name: str
    model_id: str
    api_url: Optional[str] = None
    api_key_env: str = "PROXY_API_KEY"


@dataclass(frozen=True)
class WorkerBConfig:
    """Configuration for Worker B (Likelihood Proxy)."""

    enabled: bool = True
    backend: str = "ngram"
    proxy_models: List[ProxyModelConfig] = field(
        default_factory=lambda: [
            ProxyModelConfig(
                name="open_proxy_small",
                model_id="Qwen/Qwen2.5-0.5B",
            )
        ]
    )
    max_length: int = 512
    batch_size: int = 8
    timeout_seconds: float = 15.0
    l2_reg: float = 1.0


@dataclass(frozen=True)
class WorkerCConfig:
    """Configuration for Worker C (Tone Transformer)."""

    enabled: bool = True
    backend: str = "discourse"
    model_name: str = "microsoft/deberta-v3-small"
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    max_length: int = 512
    batch_size: int = 16
    epochs: int = 2
    learning_rate: float = 2e-4
    contrastive_weight: float = 0.25
    l2_reg: float = 1.0


@dataclass(frozen=True)
class WorkerDConfig:
    """Configuration for Worker D (Intra-Lab Specialist)."""

    enabled: bool = True
    backend: str = "linear_contrast"
    l2_reg: float = 0.5
    min_pair_samples: int = 10
    fallback_margin_threshold: float = 0.22


@dataclass(frozen=True)
class MetaConfig:
    """Configuration for Level-2 Meta-Learner and Threshold Optimization."""

    backend: str = "auto"
    n_estimators: int = 200
    max_depth: int = 3
    learning_rate: float = 0.05
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    l2_reg: float = 1.0
    optimize_thresholds_oof: bool = True
    short_code_word_threshold: int = 80
    high_entropy_threshold: float = 0.85


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration for the multi-expert attribution pipeline."""

    seed: int = 42
    n_folds: int = 5
    class_names: List[str] = field(
        default_factory=lambda: ["human", "ai_general"]
    )
    sibling_pairs: List[SiblingPairConfig] = field(default_factory=list)
    id_column: str = "id"
    text_column: str = "text"
    label_column: str = "label"
    group_column: Optional[str] = None
    cache_dir: str = ".cache/multi_expert"
    output_dir: str = "artifacts/run"
    runtime_budget: RuntimeBudgetConfig = field(
        default_factory=RuntimeBudgetConfig
    )
    worker_a: WorkerAConfig = field(default_factory=WorkerAConfig)
    worker_b: WorkerBConfig = field(default_factory=WorkerBConfig)
    worker_c: WorkerCConfig = field(default_factory=WorkerCConfig)
    worker_d: WorkerDConfig = field(default_factory=WorkerDConfig)
    meta: MetaConfig = field(default_factory=MetaConfig)

    def __post_init__(self) -> None:
        """Validate configuration invariants after initialization."""
        self.validate()

    @property
    def num_classes(self) -> int:
        """Return number of target attribution classes."""
        return len(self.class_names)

    @property
    def label_to_index(self) -> Dict[str, int]:
        """Map class names to contiguous integer indices."""
        return {name: idx for idx, name in enumerate(self.class_names)}

    def validate(self) -> None:
        """Validate all configuration parameters.

        Raises:
            ValueError: If fold count, classes, siblings, or shares fail.
        """
        if self.n_folds < 2:
            raise ValueError("n_folds must be >= 2.")
        if len(self.class_names) < 2:
            raise ValueError("class_names must contain at least 2 classes.")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must not contain duplicates.")

        class_set = set(self.class_names)
        for pair in self.sibling_pairs:
            if pair.label_a not in class_set:
                raise ValueError(
                    f"Sibling label '{pair.label_a}' not in class_names."
                )
            if pair.label_b not in class_set:
                raise ValueError(
                    f"Sibling label '{pair.label_b}' not in class_names."
                )
            if pair.label_a == pair.label_b:
                raise ValueError("Sibling pair labels must be distinct.")

        rb = self.runtime_budget
        if rb.max_runtime_seconds <= 0:
            raise ValueError("max_runtime_seconds must be positive.")
        total_share = rb.level1_share + rb.worker_d_share + rb.level2_share
        if total_share > 1.0 + 1e-6 or min(
            rb.level1_share, rb.worker_d_share, rb.level2_share
        ) <= 0:
            raise ValueError(
                "Runtime budget shares must be positive and sum <= 1.0."
            )

    def fingerprint(self) -> str:
        """Return deterministic SHA-256 prefix for caching."""
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def config_from_dict(data: Dict[str, Any]) -> PipelineConfig:
    """Build a validated PipelineConfig from a raw dictionary.

    Args:
        data: Parsed configuration mapping.

    Returns:
        Validated PipelineConfig instance.
    """
    sibling_pairs = [
        SiblingPairConfig(**item) for item in data.get("sibling_pairs", [])
    ]
    wb_raw = dict(data.get("worker_b", {}))
    if "proxy_models" in wb_raw:
        wb_raw["proxy_models"] = [
            ProxyModelConfig(**pm) for pm in wb_raw["proxy_models"]
        ]

    return PipelineConfig(
        seed=data.get("seed", 42),
        n_folds=data.get("n_folds", 5),
        class_names=list(data.get("class_names", ["human", "ai_general"])),
        sibling_pairs=sibling_pairs,
        id_column=data.get("id_column", "id"),
        text_column=data.get("text_column", "text"),
        label_column=data.get("label_column", "label"),
        group_column=data.get("group_column"),
        cache_dir=data.get("cache_dir", ".cache/multi_expert"),
        output_dir=data.get("output_dir", "artifacts/run"),
        runtime_budget=RuntimeBudgetConfig(**data.get("runtime_budget", {})),
        worker_a=WorkerAConfig(**data.get("worker_a", {})),
        worker_b=WorkerBConfig(**wb_raw),
        worker_c=WorkerCConfig(**data.get("worker_c", {})),
        worker_d=WorkerDConfig(**data.get("worker_d", {})),
        meta=MetaConfig(**data.get("meta", {})),
    )


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    """Load and validate PipelineConfig from a YAML file.

    Args:
        path: Path to YAML config file.

    Returns:
        Validated PipelineConfig instance.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return config_from_dict(raw)
