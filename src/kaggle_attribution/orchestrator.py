"""Parallel Level-1 worker orchestration with caching and GPU gating."""

from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kaggle_attribution.budget import RuntimeBudgetManager
from kaggle_attribution.config import PipelineConfig
from kaggle_attribution.contracts import Level1Bundle
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.contracts import WorkerDOutput
from kaggle_attribution.contracts import WorkerOutput
from kaggle_attribution.oof import FeatureCache
from kaggle_attribution.oof import OOFAlignmentValidator
from kaggle_attribution.workers.worker_a import DelexicalizedParserWorker
from kaggle_attribution.workers.worker_b import LikelihoodProxyWorker
from kaggle_attribution.workers.worker_c import ToneTransformerWorker
from kaggle_attribution.workers.worker_d import IntraLabSpecialistWorker


WorkerTask = Tuple[
    str,
    bool,
    Callable[
        [
            Sequence[PassageSample],
            np.ndarray,
            Optional[Sequence[PassageSample]],
        ],
        Tuple[WorkerOutput, Optional[WorkerOutput]],
    ],
]


class ParallelLevel1Orchestrator:
    """Runs primary Workers A/B/C concurrently and gates Worker D."""

    def __init__(
        self,
        config: PipelineConfig,
        budget_manager: Optional[RuntimeBudgetManager] = None,
        cache: Optional[FeatureCache] = None,
    ) -> None:
        """Initialize Level-1 orchestrator."""
        self.config = config
        self.budget = budget_manager or RuntimeBudgetManager(
            config.runtime_budget
        )
        self.cache = cache or FeatureCache(
            config.cache_dir, config.fingerprint()
        )
        self.validator = OOFAlignmentValidator(
            n_folds=config.n_folds, num_classes=config.num_classes
        )
        self._gpu_sem = threading.Semaphore(
            max(config.runtime_budget.gpu_concurrency_limit, 1)
        )

    def _build_primary_tasks(self) -> List[WorkerTask]:
        tasks: List[WorkerTask] = []
        if self.config.worker_a.enabled:
            wa = DelexicalizedParserWorker(
                self.config.worker_a, self.config.num_classes
            )
            tasks.append(("worker_a", False, wa.fit_and_predict_oof))

        if self.config.worker_b.enabled:
            wb = LikelihoodProxyWorker(
                self.config.worker_b, self.config.num_classes
            )
            is_gpu = self.config.worker_b.backend == "huggingface"
            tasks.append(("worker_b", is_gpu, wb.fit_and_predict_oof))

        if self.config.worker_c.enabled:
            wc = ToneTransformerWorker(
                self.config.worker_c, self.config.num_classes
            )
            is_gpu = self.config.worker_c.backend == "deberta_lora"
            tasks.append(("worker_c", is_gpu, wc.fit_and_predict_oof))

        if not tasks:
            raise ValueError("At least one Level-1 worker must be enabled.")
        return tasks

    def _run_single_task(
        self,
        task: WorkerTask,
        train_samples: Sequence[PassageSample],
        folds: np.ndarray,
        test_samples: Optional[Sequence[PassageSample]],
    ) -> Tuple[str, WorkerOutput, Optional[WorkerOutput]]:
        name, needs_gpu, fn = task
        cached_oof = self.cache.load_worker_output("oof", name)
        cached_test = (
            self.cache.load_worker_output("test", name)
            if test_samples is not None
            else None
        )
        train_ids = [s.sample_id for s in train_samples]
        test_ids = (
            [s.sample_id for s in test_samples]
            if test_samples is not None
            else None
        )

        oof_hit = cached_oof is not None and cached_oof.sample_ids == train_ids
        test_hit = test_samples is None or (
            cached_test is not None and cached_test.sample_ids == test_ids
        )
        if oof_hit and test_hit:
            assert cached_oof is not None
            return name, cached_oof, cached_test

        if needs_gpu:
            with self._gpu_sem:
                oof_out, test_out = fn(train_samples, folds, test_samples)
        else:
            oof_out, test_out = fn(train_samples, folds, test_samples)

        self.cache.save_worker_output("oof", oof_out)
        if test_out is not None:
            self.cache.save_worker_output("test", test_out)
        return name, oof_out, test_out

    @staticmethod
    def _blend_primary_probs(
        worker_outputs: Dict[str, WorkerOutput],
    ) -> np.ndarray:
        mats = [
            worker_outputs[k].probabilities
            for k in sorted(worker_outputs.keys())
        ]
        return np.mean(np.stack(mats, axis=0), axis=0)

    def run(
        self,
        train_samples: Sequence[PassageSample],
        fold_assignments: np.ndarray,
        test_samples: Optional[Sequence[PassageSample]] = None,
    ) -> Tuple[Level1Bundle, Optional[Level1Bundle]]:
        """Execute primary Level-1 workers concurrently and gate Worker D."""
        tasks = self._build_primary_tasks()
        train_ids = [s.sample_id for s in train_samples]
        labels = np.array(
            [int(s.label) for s in train_samples if s.label is not None],
            dtype=np.int64,
        )
        oof_outputs: Dict[str, WorkerOutput] = {}
        test_outputs: Dict[str, WorkerOutput] = {}

        with self.budget.track_stage("level1"):
            n_threads = min(
                len(tasks),
                max(self.config.runtime_budget.max_parallel_workers, 1),
            )
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                futures = [
                    pool.submit(
                        self._run_single_task,
                        task,
                        train_samples,
                        fold_assignments,
                        test_samples,
                    )
                    for task in tasks
                ]
                for fut in futures:
                    name, oof_out, test_out = fut.result()
                    oof_outputs[name] = oof_out
                    if test_out is not None:
                        test_outputs[name] = test_out

        self.validator.validate_bundle(train_ids, fold_assignments, oof_outputs)
        if test_samples is not None:
            test_ids = [s.sample_id for s in test_samples]
            self.validator.validate_bundle(test_ids, None, test_outputs)

        primary_oof_probs = self._blend_primary_probs(oof_outputs)
        primary_test_probs = (
            self._blend_primary_probs(test_outputs)
            if test_samples is not None
            else None
        )

        oof_d: Optional[WorkerDOutput] = None
        test_d: Optional[WorkerDOutput] = None
        with self.budget.track_stage("worker_d"):
            worker_d = IntraLabSpecialistWorker(
                config=self.config.worker_d,
                sibling_pairs=self.config.sibling_pairs,
                label_to_index=self.config.label_to_index,
            )
            oof_d, test_d = worker_d.fit_and_predict_oof(
                train_samples=train_samples,
                fold_assignments=fold_assignments,
                primary_oof_probs=primary_oof_probs,
                test_samples=test_samples,
                primary_test_probs=primary_test_probs,
            )

        oof_bundle = Level1Bundle(
            sample_ids=train_ids,
            worker_outputs=oof_outputs,
            worker_d_output=oof_d,
            fold_assignments=np.asarray(fold_assignments, dtype=np.int64),
            labels=labels if len(labels) == len(train_samples) else None,
        )
        test_bundle: Optional[Level1Bundle] = None
        if test_samples is not None:
            test_bundle = Level1Bundle(
                sample_ids=[s.sample_id for s in test_samples],
                worker_outputs=test_outputs,
                worker_d_output=test_d,
            )
        return oof_bundle, test_bundle
