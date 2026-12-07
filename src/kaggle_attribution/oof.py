"""Strict out-of-fold splitting, alignment validation, and disk caching."""

from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import WorkerOutput


class StratifiedFoldAssigner:
    """Deterministic stratified (and optionally group-aware) K-fold assigner.

    Attributes:
        n_folds: Number of cross-validation folds.
        seed: Random seed governing tie-breaking and shuffling.
    """

    def __init__(self, n_folds: int, seed: int = 42) -> None:
        """Initialize the fold assigner.

        Args:
            n_folds: Number of folds (>= 2).
            seed: Deterministic RNG seed.

        Raises:
            ValueError: If n_folds < 2.
        """
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2.")
        self.n_folds = n_folds
        self.seed = seed

    def assign(self, samples: Sequence[PassageSample]) -> np.ndarray:
        """Assign each sample to a fold index in [0, n_folds).

        Args:
            samples: Sequence of labeled PassageSample records.

        Returns:
            1D int64 array of fold indices aligned with samples.

        Raises:
            ValueError: If any sample lacks an integer label or samples empty.
        """
        if not samples:
            raise ValueError("Cannot assign folds for empty sample list.")
        rng = np.random.default_rng(self.seed)
        folds = np.full(len(samples), -1, dtype=np.int64)

        has_groups = any(s.group_id is not None for s in samples)
        if has_groups:
            return self._assign_grouped(samples, rng, folds)

        by_class: Dict[int, List[int]] = defaultdict(list)
        for idx, sample in enumerate(samples):
            if sample.label is None:
                raise ValueError(
                    f"Sample '{sample.sample_id}' is missing a label."
                )
            by_class[int(sample.label)].append(idx)

        for label_val in sorted(by_class.keys()):
            indices = np.array(by_class[label_val], dtype=np.int64)
            rng.shuffle(indices)
            for pos, sample_idx in enumerate(indices):
                folds[sample_idx] = pos % self.n_folds

        return folds

    def _assign_grouped(
        self,
        samples: Sequence[PassageSample],
        rng: np.random.Generator,
        folds: np.ndarray,
    ) -> np.ndarray:
        """Assign folds preserving group boundaries with class balancing."""
        groups: Dict[str, List[int]] = defaultdict(list)
        for idx, sample in enumerate(samples):
            if sample.label is None:
                raise ValueError(
                    f"Sample '{sample.sample_id}' is missing a label."
                )
            key = (
                sample.group_id
                if sample.group_id is not None
                else f"__solo_{sample.sample_id}"
            )
            groups[key].append(idx)

        group_items = list(groups.items())
        rng.shuffle(group_items)
        group_items.sort(key=lambda item: len(item[1]), reverse=True)

        fold_counts = np.zeros(self.n_folds, dtype=np.int64)
        fold_class_counts: Dict[int, Dict[int, int]] = {
            f: defaultdict(int) for f in range(self.n_folds)
        }

        for _, member_indices in group_items:
            primary_label = int(samples[member_indices[0]].label or 0)
            best_fold = min(
                range(self.n_folds),
                key=lambda f: (
                    fold_class_counts[f][primary_label],
                    int(fold_counts[f]),
                    f,
                ),
            )
            for idx in member_indices:
                folds[idx] = best_fold
                lbl = int(samples[idx].label or 0)
                fold_class_counts[best_fold][lbl] += 1
            fold_counts[best_fold] += len(member_indices)

        return folds


class OOFAlignmentValidator:
    """Validates strict OOF sample, fold, and tensor alignment."""

    def __init__(self, n_folds: int, num_classes: int) -> None:
        """Initialize validator.

        Args:
            n_folds: Expected number of folds.
            num_classes: Expected number of target classes.
        """
        self.n_folds = n_folds
        self.num_classes = num_classes

    def validate_bundle(
        self,
        expected_sample_ids: Sequence[str],
        fold_assignments: Optional[np.ndarray],
        worker_outputs: Dict[str, WorkerOutput],
    ) -> None:
        """Verify alignment across fold indices and all Level-1 worker outputs.

        Args:
            expected_sample_ids: Ground-truth ordered passage IDs.
            fold_assignments: Optional array of fold indices (N,).
            worker_outputs: Mapping from worker name to WorkerOutput.

        Raises:
            ValueError: If any alignment, fold, or shape invariant fails.
        """
        n_rows = len(expected_sample_ids)
        if not worker_outputs:
            raise ValueError("worker_outputs cannot be empty.")

        if fold_assignments is not None:
            folds = np.asarray(fold_assignments, dtype=np.int64)
            if folds.shape != (n_rows,):
                raise ValueError("fold_assignments shape mismatch.")
            if np.any(folds < 0) or np.any(folds >= self.n_folds):
                raise ValueError("Invalid fold index detected.")

        expected_list = list(expected_sample_ids)
        for name, out in worker_outputs.items():
            if out.sample_ids != expected_list:
                raise ValueError(
                    f"Worker '{name}' sample_ids are misaligned."
                )
            if out.probabilities.shape != (n_rows, self.num_classes):
                raise ValueError(
                    f"Worker '{name}' shape {out.probabilities.shape} does not "
                    f"match ({n_rows}, {self.num_classes})."
                )
            row_sums = np.sum(out.probabilities, axis=1)
            if not np.allclose(row_sums, 1.0, atol=1e-4):
                raise ValueError(
                    f"Worker '{name}' probabilities do not sum to 1."
                )


class FeatureCache:
    """Disk-backed cache for Level-1 OOF and test outputs keyed by config."""

    def __init__(self, cache_dir: str | Path, fingerprint: str) -> None:
        """Initialize disk cache scoped to a config fingerprint.

        Args:
            cache_dir: Base directory for cached artifacts.
            fingerprint: Deterministic config fingerprint hash.
        """
        self.root = Path(cache_dir) / fingerprint

    def _entry_paths(self, split: str, worker_name: str) -> tuple[Path, Path]:
        safe_split = split.replace("/", "_")
        safe_worker = worker_name.replace("/", "_")
        npz_path = self.root / f"{safe_split}_{safe_worker}.npz"
        meta_path = self.root / f"{safe_split}_{safe_worker}.json"
        return npz_path, meta_path

    def save_worker_output(self, split: str, output: WorkerOutput) -> None:
        """Persist a WorkerOutput to disk."""
        self.root.mkdir(parents=True, exist_ok=True)
        npz_path, meta_path = self._entry_paths(split, output.worker_name)
        arrays: Dict[str, np.ndarray] = {
            "logits": output.logits,
            "probabilities": output.probabilities,
        }
        if output.aux_features is not None:
            arrays["aux_features"] = output.aux_features
        np.savez_compressed(npz_path, **arrays)

        meta = {
            "worker_name": output.worker_name,
            "sample_ids": output.sample_ids,
            "elapsed_seconds": float(output.elapsed_seconds),
            "metadata": output.metadata,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_worker_output(
        self, split: str, worker_name: str
    ) -> Optional[WorkerOutput]:
        """Load cached WorkerOutput if present for current fingerprint."""
        npz_path, meta_path = self._entry_paths(split, worker_name)
        if not npz_path.exists() or not meta_path.exists():
            return None

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as data:
            logits = data["logits"]
            probabilities = data["probabilities"]
            aux = data["aux_features"] if "aux_features" in data else None

        return WorkerOutput(
            worker_name=meta["worker_name"],
            sample_ids=list(meta["sample_ids"]),
            logits=logits,
            probabilities=probabilities,
            elapsed_seconds=float(meta.get("elapsed_seconds", 0.0)),
            aux_features=aux,
            metadata=dict(meta.get("metadata", {})),
        )
