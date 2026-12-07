"""Kaggle 9-hour runtime budget tracking and tiered compute allocator."""

from contextlib import contextmanager
import time
from typing import Callable, Dict, Iterator

from kaggle_attribution.config import RuntimeBudgetConfig


class RuntimeBudgetExceededError(RuntimeError):
    """Raised when elapsed pipeline time exceeds strict Kaggle limit."""


class RuntimeBudgetManager:
    """Tracks stage timings and tiered reasoning/compute budgets.

    Attributes:
        config: RuntimeBudgetConfig specifying total seconds and shares.
        stage_timings: Recorded wall-clock duration per pipeline stage.
    """

    def __init__(
        self,
        config: RuntimeBudgetConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize budget tracker.

        Args:
            config: RuntimeBudgetConfig instance.
            clock: Monotonic clock function returning seconds.
        """
        self.config = config
        self._clock = clock
        self._start_time = self._clock()
        self.stage_timings: Dict[str, float] = {}

    def stage_budget(self, stage_name: str) -> float:
        """Return allocated wall-clock seconds for a named pipeline stage.

        Args:
            stage_name: One of 'level1', 'worker_d', or 'level2'.

        Returns:
            Seconds allocated to the stage.

        Raises:
            ValueError: If stage_name is unrecognized.
        """
        shares = {
            "level1": self.config.level1_share,
            "worker_d": self.config.worker_d_share,
            "level2": self.config.level2_share,
        }
        if stage_name not in shares:
            raise ValueError(f"Unknown stage '{stage_name}'.")
        return float(self.config.max_runtime_seconds * shares[stage_name])

    def thinking_tier(self, stage_name: str) -> str:
        """Return configured thinking/compute tier for a stage."""
        if stage_name in {"level1", "worker_d"}:
            return self.config.level1_thinking_budget
        if stage_name == "level2":
            return self.config.level2_thinking_budget
        raise ValueError(f"Unknown stage '{stage_name}'.")

    def total_elapsed(self) -> float:
        """Return total seconds elapsed since manager initialization."""
        return max(0.0, float(self._clock() - self._start_time))

    def remaining_total(self) -> float:
        """Return remaining seconds within max_runtime_seconds."""
        return float(self.config.max_runtime_seconds - self.total_elapsed())

    def check_budget(self, strict: bool = False) -> bool:
        """Verify whether execution remains inside total budget.

        Args:
            strict: If True, raise RuntimeBudgetExceededError on overrun.

        Returns:
            True if within budget, False otherwise.
        """
        within_limit = self.remaining_total() >= 0.0
        if strict and not within_limit:
            raise RuntimeBudgetExceededError(
                f"Elapsed {self.total_elapsed():.2f}s exceeds budget "
                f"{self.config.max_runtime_seconds:.2f}s."
            )
        return within_limit

    @contextmanager
    def track_stage(self, stage_name: str) -> Iterator[None]:
        """Context manager recording elapsed wall-clock seconds for a stage."""
        t0 = self._clock()
        try:
            yield
        finally:
            elapsed = max(0.0, float(self._clock() - t0))
            self.stage_timings[stage_name] = (
                self.stage_timings.get(stage_name, 0.0) + elapsed
            )
