import pytest

from kvcalib.monitor.aci import ACIDriftMonitor, GuaranteeInvalidatedError


def test_construction_validates_parameters():
    with pytest.raises(ValueError):
        ACIDriftMonitor(target_alpha=0.0)
    with pytest.raises(ValueError):
        ACIDriftMonitor(target_alpha=1.0)
    with pytest.raises(ValueError):
        ACIDriftMonitor(target_alpha=0.5, bound=0.0)
    with pytest.raises(ValueError):
        ACIDriftMonitor(target_alpha=0.5, gamma=0.0)
    with pytest.raises(ValueError):
        ACIDriftMonitor(target_alpha=0.5, drift_margin=0.0)


def test_update_validates_loss_range():
    monitor = ACIDriftMonitor(target_alpha=0.5)
    with pytest.raises(ValueError):
        monitor.update(-0.1)
    with pytest.raises(ValueError):
        monitor.update(1.1)


def test_does_not_raise_on_losses_tracking_the_target():
    monitor = ACIDriftMonitor(target_alpha=0.5, gamma=0.1, drift_margin=0.25)
    for loss in [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0] * 5:
        state = monitor.update(loss)
    assert not monitor.invalidated
    assert state.step == 40


def test_raises_on_sustained_high_loss_stream():
    monitor = ACIDriftMonitor(target_alpha=0.2, gamma=0.1, drift_margin=0.25)
    with pytest.raises(GuaranteeInvalidatedError):
        for _ in range(100):
            monitor.update(1.0)
    assert monitor.invalidated


def test_stays_invalidated_and_reraises_until_reset():
    monitor = ACIDriftMonitor(target_alpha=0.1, gamma=0.2, drift_margin=0.2)
    first_error = None
    try:
        for _ in range(100):
            monitor.update(1.0)
    except GuaranteeInvalidatedError as e:
        first_error = e
    assert first_error is not None
    assert monitor.invalidated

    # Even a perfect (zero-loss) round after invalidation re-raises the same error --
    # the monitor does not silently self-heal.
    with pytest.raises(GuaranteeInvalidatedError) as excinfo:
        monitor.update(0.0)
    assert excinfo.value is first_error

    monitor.reset()
    assert not monitor.invalidated
    assert monitor.step == 0
    state = monitor.update(0.0)
    assert state.step == 1


def test_error_carries_state_for_telemetry():
    monitor = ACIDriftMonitor(target_alpha=0.1, gamma=0.2, drift_margin=0.2)
    with pytest.raises(GuaranteeInvalidatedError) as excinfo:
        for _ in range(100):
            monitor.update(1.0)
    state = excinfo.value.state
    assert state is not None
    assert state.step == monitor.step
    assert state.alpha_t == monitor.alpha_t


def test_respects_custom_bound():
    # A loss bounded in [0, 4] behaving perfectly at the target should not raise.
    monitor = ACIDriftMonitor(target_alpha=0.5, bound=4.0, gamma=0.1, drift_margin=0.25)
    for _ in range(20):
        monitor.update(2.0)  # err_t = 2.0 / 4.0 = 0.5 == target_alpha
    assert not monitor.invalidated
