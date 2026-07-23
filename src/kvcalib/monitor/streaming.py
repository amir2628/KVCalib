"""Streaming/online recalibration: incremental, windowed re-fitting of a
`Calibrator`, triggered by its own `ACIDriftMonitor`.

Design note (Phase 4): this is deliberately *not* an online generalization of CRC
itself. Gibbs & Candès' ACI recursion -- the basis of `ACIDriftMonitor` -- is, in
the original paper, an online recalibration mechanism: at every round it
recomputes a threshold at an adjusted `alpha_t`. Doing that for real here would
need the full per-budget loss curve for each live round, not just the one scalar
`realized_loss` the drift monitor consumes -- which would mean evaluating every
candidate budget on every live request, i.e. paying full batch-calibration cost
continuously instead of once. `StreamingCalibrator` does not do that. It only
automates *when* and *on what window* an already-existing `Calibrator.recalibrate()`
gets called -- orchestration, not a new calibration algorithm.

Four costs/limitations of this design, stated plainly rather than left implicit:

1. No measurement-cost optimization. `recalibrate_now()` re-measures every prompt
   currently in the window via real model generation at every grid budget --
   identical cost to calling `Calibrator.recalibrate()` manually on that same
   list. Retaining already-measured losses for prompts that stay in the window
   across rounds (only measuring the delta) is deliberately not implemented:
   `Calibrator`'s guarantee and its monotonicity check both assume every row in
   the loss matrix was measured under the same backend/loss/model configuration;
   silently splicing in rows measured under a since-changed configuration would
   be a real correctness bug, not just a missed optimization, so this is left as
   explicit future work rather than attempted here.
2. Requires an ongoing source of freshly-labeled prompts. CRC needs ground-truth
   `reference_answer`s to measure per-budget loss; live production traffic
   essentially never carries that. `observe_labeled()` must be fed from
   somewhere with real labels (a periodic human-labeled sample, a refreshed
   held-out eval set, delayed ground truth if the domain has it) -- this is not
   a gap specific to KVCalib; even Gibbs & Candès' own applications rely on
   ground truth eventually arriving. If a deployment has no ongoing source of
   labeled data, streaming recalibration is not meaningful for it.
3. Window size trades directly against the minimum-n floor, the same tension as
   a small Mondrian group in Phase 3's group-conditional work, just along the
   time axis instead of the group axis. A smaller/faster-decaying window reacts
   sooner to drift but sits closer to (or below) `minimum_calibration_size`.
   `recalibrate_now()` raises the existing `InsufficientCalibrationDataError`
   exactly as a manual `.fit()` would if the window is too small -- no new
   exception type, no special-casing.
4. No formal guarantee for the windowing policy itself. Between two
   recalibrations the guarantee is exactly as strong as any ordinary CRC fit (it
   is mathematically identical to calling `.fit()` on whatever is in the window
   at that moment). But which points are kept or dropped as the window slides is
   a heuristic fixed-size FIFO, not derived from Barber, Candès, Ramdas &
   Tibshirani's weighted nonexchangeable conformal prediction (arXiv:2202.13415)
   -- the actual rigorous machinery for discounting older calibration points
   under drift. That is a deliberately simpler approximation, not the formally
   optimal version.
"""

from __future__ import annotations

from typing import Any

from kvcalib.core.calibrator import Calibrator
from kvcalib.core.result import CalibrationResult
from kvcalib.core.types import CalibrationPrompt
from kvcalib.monitor.aci import ACIDriftMonitor, DriftMonitorState

__all__ = ["StreamingCalibrator"]


class StreamingCalibrator:
    """Orchestrates a `Calibrator` + `ACIDriftMonitor` pair over a fixed-size
    sliding window of the most recently supplied labeled calibration prompts.

    Does not change `Calibrator`'s or `ACIDriftMonitor`'s public API -- both are
    used exactly as documented elsewhere; this class only decides when to call
    `Calibrator.recalibrate()` and with which prompts.
    """

    def __init__(
        self,
        calibrator: Calibrator,
        window_size: int,
        gamma: float = 0.1,
        drift_margin: float = 0.25,
    ):
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.calibrator = calibrator
        self.window_size = window_size
        self.gamma = gamma
        self.drift_margin = drift_margin
        self._window: list[CalibrationPrompt] = []
        self.monitor = self._new_monitor()

    def _new_monitor(self) -> ACIDriftMonitor:
        """Always built fresh from the wrapped `Calibrator`'s *current*
        `alpha`/loss bound -- never carried over from a previous monitor
        instance -- so a reset monitor is guaranteed to track what the most
        recent recalibration actually certified, not a stale target left over
        from before it. A recalibration that changed the certified budget
        without updating what the monitor measures against would quietly
        undermine the entire point of this feature.

        As of this writing, `Calibrator.alpha` and `Calibrator.loss` are fixed
        for the object's lifetime -- `.fit()`/`.recalibrate()` take no `alpha`
        parameter and never reassign `self.alpha` -- so this value happens not
        to change across recalibrations today. Reading it fresh here rather
        than reusing a monitor built once at `StreamingCalibrator.__init__` time
        means this stays correct even if that ever changes; correctness does not
        depend on an invariant this class doesn't itself enforce.
        """
        bound = getattr(self.calibrator.loss, "bound", 1.0)
        return ACIDriftMonitor(
            target_alpha=self.calibrator.alpha,
            bound=bound,
            gamma=self.gamma,
            drift_margin=self.drift_margin,
        )

    def observe_labeled(self, prompt: CalibrationPrompt) -> None:
        """Append one freshly-labeled prompt to the rolling window, evicting the
        oldest if now over `window_size`. Does not measure anything or trigger
        recalibration by itself -- measurement only happens in
        `recalibrate_now()`."""
        self._window.append(prompt)
        if len(self._window) > self.window_size:
            self._window = self._window[-self.window_size :]

    def observe_live(self, realized_loss: float) -> DriftMonitorState:
        """Feed one live generation's realized loss, measured under whatever
        budget `self.calibrator` currently has certified, into the drift
        monitor. Propagates `GuaranteeInvalidatedError` unchanged -- this class
        does not decide what to do about drift, it only detects it; the caller
        decides whether/when to call `recalibrate_now()`."""
        return self.monitor.update(realized_loss)

    def recalibrate_now(
        self,
        model: Any,
        budget_grid: list[int] | None = None,
        tokenizer: Any = None,
        max_new_tokens: int = 32,
    ) -> CalibrationResult:
        """Re-fit `self.calibrator` on exactly the prompts currently in the
        window, then replace the drift monitor with a fresh one tracking the
        just-recalibrated budget.

        `budget_grid` is forwarded to `Calibrator.recalibrate()` unchanged: omit
        it to reuse the grid from `self.calibrator`'s last fit (the normal case --
        `StreamingCalibrator` is meant to orchestrate *ongoing* recalibration of
        an already-established `Calibrator`), or pass one explicitly if
        `self.calibrator` has never been fit before this call.

        Raises `InsufficientCalibrationDataError` exactly as a manual `.fit()`
        would if the current window doesn't clear the minimum-n floor for
        `self.calibrator.alpha` -- see the module docstring's cost/limitation
        notes 1 and 3 before relying on this in a fast-drifting deployment.
        """
        result = self.calibrator.recalibrate(
            list(self._window), model, budget_grid=budget_grid, tokenizer=tokenizer, max_new_tokens=max_new_tokens
        )
        self.monitor = self._new_monitor()
        return result
