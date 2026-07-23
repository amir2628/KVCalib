"""Online drift monitor based on Adaptive Conformal Inference (Gibbs & Candès,
arXiv:2106.00170).

ACI tracks an online threshold via the recursion

    alpha_{t+1} = alpha_t + gamma * (alpha - err_t)

where `alpha` is a fixed target rate and `err_t` is this round's realized error in
[0, 1]. Gibbs & Candès use this to keep a *prediction set's* long-run miscoverage
rate at `alpha` under arbitrary, possibly adversarial distribution shift, with no
exchangeability assumption: whenever the recent error rate runs above `alpha`,
`alpha_t` drifts down; whenever it runs below, `alpha_t` drifts up.

KVCalib does not use `alpha_t` to pick a new budget online -- Phase 2 does not add
streaming/online recalibration (that's Phase 4's optional extension); the calibrated
budget stays fixed until someone explicitly recalibrates on a fresh batch. Instead,
`alpha_t`'s own trajectory is repurposed here as a **monitoring statistic**: `err_t`
is each live prompt's realized loss under the already-calibrated, fixed budget
(normalized to [0, 1] by the loss's own bound) -- the natural continuous
generalization of ACI's original 0/1 miscoverage indicator to a bounded-loss
risk-control setting, since CRC's guarantee is a bound on E[loss], not a miscoverage
rate. If `alpha_t` drifts down far enough below the calibrated target that no valid
probability could reconcile the recursion with the target rate, that is read as
live traffic having drifted enough that the calibration guarantee no longer applies,
and `ACIDriftMonitor.update()` raises `GuaranteeInvalidatedError`.

This deliberately does not fire on the very first sample (or first several) that
happen to exceed alpha: real per-prompt losses are noisy even under perfectly
exchangeable traffic (a handful of consecutive high-loss prompts happens by chance),
and ACI's step-size-gamma recursion is exactly what smooths over that noise while
still reacting to a sustained shift -- see
`docs/negative_controls.md`'s "Drift monitor" section for a concrete replay showing a
naive running-mean trigger would have false-alarmed on legitimate, un-shifted
traffic for the same reason.

Known limitation: the default `gamma`/`drift_margin` below are empirically tuned and
validated against exactly one real replay at exactly one calibrated alpha, not a
formal false-alarm-rate guarantee the way CRC's own budget selection is -- see
`docs/negative_controls.md`'s "Known limitations" note before relying on these
defaults at a different alpha or against a differently-shaped shift.
"""

from __future__ import annotations

from dataclasses import dataclass

from kvcalib.monitor.exceptions import GuaranteeInvalidatedError

__all__ = ["ACIDriftMonitor", "DriftMonitorState", "GuaranteeInvalidatedError"]


@dataclass(frozen=True)
class DriftMonitorState:
    """Point-in-time state of an `ACIDriftMonitor`, returned by `.update()` on every
    call (including the one that raises) for logging/telemetry."""

    step: int
    alpha_t: float
    last_err: float
    running_mean_err: float


class ACIDriftMonitor:
    """Online tracker that flags when a fixed calibrated budget's guarantee stops
    holding on live traffic.

    Parameters
    ----------
    target_alpha : float
        The alpha the budget was calibrated at (`Calibrator.alpha`).
    bound : float
        The loss's almost-sure upper bound B (`getattr(loss, "bound", 1.0)`) --
        `realized_loss` passed to `.update()` is normalized by this to get `err_t`
        in [0, 1].
    gamma : float
        ACI step size. Larger reacts faster to real drift but is noisier (more
        prone to a false flag from an unlucky run of high-loss prompts); smaller is
        slower but steadier. Default 0.1 is on the responsive end but was checked
        (see `docs/negative_controls.md`) not to false-flag on real, un-shifted
        calibration-consistent traffic at the paired default `drift_margin`.
    drift_margin : float
        `.update()` raises once `alpha_t <= target_alpha - drift_margin`. Default
        0.25: checked to leave a real margin against the noise level actually
        observed in a real per-prompt loss stream at this `gamma` (a smaller margin,
        e.g. 0.2, did false-flag on real un-shifted traffic in that check), while
        still being conclusively distinct from "cannot possibly recover"
        (`alpha_t <= 0`), which would only ever fire after a much longer, more
        extreme run of misses than a real deployment should have to tolerate before
        being told something is wrong.
    """

    def __init__(
        self,
        target_alpha: float,
        bound: float = 1.0,
        gamma: float = 0.1,
        drift_margin: float = 0.25,
    ):
        if not (0.0 < target_alpha < 1.0):
            raise ValueError(f"target_alpha must be in (0, 1), got {target_alpha}")
        if bound <= 0.0:
            raise ValueError(f"bound must be positive, got {bound}")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        if drift_margin <= 0.0:
            raise ValueError(f"drift_margin must be positive, got {drift_margin}")
        self.target_alpha = target_alpha
        self.bound = bound
        self.gamma = gamma
        self.drift_margin = drift_margin
        self._reset_state()

    def _reset_state(self) -> None:
        self.alpha_t = self.target_alpha
        self._step = 0
        self._err_sum = 0.0
        self._invalidated_error: GuaranteeInvalidatedError | None = None

    @property
    def step(self) -> int:
        return self._step

    @property
    def invalidated(self) -> bool:
        return self._invalidated_error is not None

    def update(self, realized_loss: float) -> DriftMonitorState:
        """Feed one live prompt's realized loss under the fixed calibrated budget.

        Raises `GuaranteeInvalidatedError` the round drift is first detected, and on
        every subsequent call, until `.reset()` is called -- once flagged, the
        monitor does not silently un-flag itself just because `alpha_t` happens to
        recover, since that recovery says nothing about whether the underlying
        traffic is still the one the budget was calibrated on. Call `.reset()` only
        after actually recalibrating on a fresh representative batch.
        """
        if self._invalidated_error is not None:
            raise self._invalidated_error

        if not (0.0 <= realized_loss <= self.bound):
            raise ValueError(f"realized_loss must lie in [0, {self.bound}], got {realized_loss}")

        err_t = realized_loss / self.bound
        self.alpha_t = self.alpha_t + self.gamma * (self.target_alpha - err_t)
        self._step += 1
        self._err_sum += err_t
        state = DriftMonitorState(
            step=self._step,
            alpha_t=self.alpha_t,
            last_err=err_t,
            running_mean_err=self._err_sum / self._step,
        )

        floor = self.target_alpha - self.drift_margin
        if self.alpha_t <= floor:
            error = GuaranteeInvalidatedError(
                f"Live traffic has drifted from the calibration distribution: after "
                f"{state.step} observations, the ACI-tracked effective alpha has "
                f"fallen to {self.alpha_t:.4f} (>= {self.drift_margin} below the "
                f"calibrated target of {self.target_alpha}), meaning realized risk "
                f"under the calibrated budget is running well above what "
                f"{self.target_alpha} certified (running mean realized loss so far: "
                f"{state.running_mean_err:.4f}). This guarantee should be treated as "
                f"broken -- recalibrate on a fresh representative batch before "
                f"continuing to serve at the current budget.",
                state=state,
            )
            self._invalidated_error = error
            raise error
        return state

    def reset(self) -> None:
        """Clear the invalidated flag and restart the online tracker from
        `target_alpha`. Call this only after actually recalibrating on a fresh
        batch -- the old `alpha_t` trajectory is not meaningful once the budget it
        was tracking has changed."""
        self._reset_state()
