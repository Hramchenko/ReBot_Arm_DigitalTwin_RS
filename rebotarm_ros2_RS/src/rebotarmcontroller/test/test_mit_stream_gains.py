"""Client MIT gain overrides on the cmd/mit stream (kp/kd/tau per joint).

The topic's kp/kd/tau fields used to be accepted and dropped; the stream now
carries them per joint while it is the live reference. These tests pin the
semantics: positive gains override that joint only, zeros and NaN keep the
driver's configured gains (a default-constructed message is all zeros — it
must not disarm the arm), the tau field is a clamped ADDITION to the gravity
feed-forward, and every other authority (pos_vel stream, leader teleop, safe
home, a fresh stream) resets the overrides.
"""

import threading
from types import SimpleNamespace

import numpy as np

from rebotarmcontroller.hardware_manager import (
    HardwareManager,
    _MAX_STREAM_KP,
    _MAX_STREAM_TAU_ADD_NM,
    _stream_gain_override,
    _stream_tau_override,
)


def _manager():
    manager = HardwareManager.__new__(HardwareManager)
    n = 6
    manager._cmd_lock = threading.Lock()
    # joint_names/mode are properties over the arm group.
    manager._arm_group = SimpleNamespace(
        joint_names=[f"joint{i}" for i in range(1, n + 1)],
        mode=None,
        _mit_kp=np.array([80.0, 150.0, 150.0, 50.0, 50.0, 50.0]),
        _mit_kd=np.array([5.0, 10.0, 10.0, 5.0, 4.0, 4.0]),
    )
    manager._state_machine = "IDLE"
    manager._begin_lowlevel_streaming = lambda required_mode: setattr(
        manager._arm_group, "mode", required_mode
    )
    manager._lowlevel_pos_target = None
    manager._endpos_ctrl = SimpleNamespace(_q_target=np.zeros(n))
    manager._mit_stream_target = None
    manager._mit_stream_vlim = np.full(n, 1.2)
    manager._mit_stream_velocity = np.zeros(n)
    manager._mit_stream_acceleration = np.zeros(n)
    manager._mit_stream_last_time = 0.0
    manager._mit_stream_kp = np.full(n, np.nan)
    manager._mit_stream_kd = np.full(n, np.nan)
    manager._mit_stream_tau = np.zeros(n)
    manager._mit_gripper_kp = None
    manager._mit_gripper_kd = None
    manager._mit_gripper_target = None
    manager._gripper_target_position = None
    manager._gripper_mit_kp = 50.0
    manager._gripper_mit_kd = 4.0
    manager.set_state_machine = lambda state: setattr(manager, "_state_machine", state)
    return manager


def test_stream_gain_override_semantics():
    # Zeros, negatives and non-finite keep the driver's gain (NaN).
    for bad in (0.0, -1.0, float("nan"), float("inf"), -float("inf")):
        assert np.isnan(_stream_gain_override(bad, _MAX_STREAM_KP))
    # Positive values pass through, oversized ones clamp to the cap.
    assert _stream_gain_override(80.0, 1000.0) == 80.0
    assert _stream_gain_override(5000.0, 1000.0) == 1000.0


def test_stream_tau_override_is_clamped_addition():
    assert _stream_tau_override(0.0) == 0.0
    assert _stream_tau_override(2.5) == 2.5
    assert _stream_tau_override(-2.5) == -2.5
    assert _stream_tau_override(100.0) == _MAX_STREAM_TAU_ADD_NM
    assert _stream_tau_override(float("nan")) == 0.0


def test_send_joint_mit_cmd_stores_overrides_per_joint():
    manager = _manager()
    manager._state_machine = "LOWLEVEL_STREAMING"
    manager._arm_group.mode = "mit"
    manager._mit_stream_target = np.zeros(6)

    HardwareManager.send_joint_mit_cmd(
        manager, "joint2", 0.1, 1.0, 80.0, 4.0, 2.5
    )

    assert manager._mit_stream_kp[1] == 80.0
    assert manager._mit_stream_kd[1] == 4.0
    assert manager._mit_stream_tau[1] == 2.5
    # Other joints are untouched: the override is per joint.
    assert np.isnan(manager._mit_stream_kp[0])
    assert np.isnan(manager._mit_stream_kd[0])
    assert manager._mit_stream_tau[0] == 0.0


def test_send_joint_mit_cmd_zeros_keep_driver_gains():
    manager = _manager()
    manager._state_machine = "LOWLEVEL_STREAMING"
    manager._arm_group.mode = "mit"
    manager._mit_stream_target = np.zeros(6)

    # A default-constructed JointMitCmd is all zeros: nothing may change.
    HardwareManager.send_joint_mit_cmd(manager, "joint1", 0.0, 0.0, 0.0, 0.0, 0.0)

    assert np.isnan(manager._mit_stream_kp[0])
    assert np.isnan(manager._mit_stream_kd[0])
    assert manager._mit_stream_tau[0] == 0.0


def test_fresh_stream_clears_previous_overrides():
    manager = _manager()
    manager._state_machine = "LOWLEVEL_STREAMING"
    manager._arm_group.mode = "mit"
    manager._mit_stream_target = np.zeros(6)
    manager._mit_stream_kp[:] = 42.0
    manager._mit_stream_tau[:] = 1.0

    # Not continuing (mode reset): the fresh stream must start clean…
    manager._arm_group.mode = None
    HardwareManager.send_joint_mit_cmd(manager, "joint3", 0.0, 1.0, 0.0, 0.0, 0.0)
    # …and only this frame's (zero) overrides remain.
    assert np.all(np.isnan(manager._mit_stream_kp))
    assert np.all(manager._mit_stream_tau == 0.0)


def test_stream_mit_gains_compose_over_driver_defaults():
    manager = _manager()
    manager._leader_mit_kp = np.full(6, 30.0)
    manager._leader_mit_kd = np.full(6, 2.0)
    manager._mit_stream_target = np.zeros(6)
    manager._arm_group.mode = "mit"

    # No overrides: exactly the driver's gains, no tau addition.
    kp, kd, tau_add = manager._stream_mit_gains(leader_following=False)
    np.testing.assert_allclose(kp, manager._arm_group._mit_kp)
    np.testing.assert_allclose(kd, manager._arm_group._mit_kd)
    assert np.all(tau_add == 0.0)

    # Softer joint2 and a positive tau addition on joint1 only.
    manager._mit_stream_kp[1] = 40.0
    manager._mit_stream_tau[0] = 3.0
    kp, kd, tau_add = manager._stream_mit_gains(leader_following=False)
    assert kp[1] == 40.0
    assert kp[0] == 80.0  # untouched joint keeps the driver's gain
    assert tau_add[0] == 3.0 and tau_add[1] == 0.0

    # The leader teleop ignores the stream's overrides entirely.
    kp, kd, tau_add = manager._stream_mit_gains(leader_following=True)
    np.testing.assert_allclose(kp, 30.0)
    np.testing.assert_allclose(kd, 2.0)
    assert np.all(tau_add == 0.0)

    # A pos_vel low-level stream does not apply them either.
    manager._arm_group.mode = "pos_vel"
    kp, kd, tau_add = manager._stream_mit_gains(leader_following=False)
    np.testing.assert_allclose(kp, manager._arm_group._mit_kp)
    assert np.all(tau_add == 0.0)


def test_clear_mit_stream_overrides_resets_everything():
    manager = _manager()
    manager._mit_stream_kp[:] = 80.0
    manager._mit_stream_kd[:] = 5.0
    manager._mit_stream_tau[:] = 2.0
    manager._mit_gripper_kp = 60.0
    manager._mit_gripper_kd = 5.0

    manager._clear_mit_stream_overrides()

    assert np.all(np.isnan(manager._mit_stream_kp))
    assert np.all(np.isnan(manager._mit_stream_kd))
    assert np.all(manager._mit_stream_tau == 0.0)
    assert manager._mit_gripper_kp is None
    assert manager._mit_gripper_kd is None


def test_gripper_mit_cmd_overrides():
    manager = _manager()
    manager._begin_gripper_command = lambda allow_endpos=False: None
    manager._begin_gripper_lowlevel = lambda required_mode: None
    manager._safe_gripper = None

    HardwareManager.send_gripper_mit_cmd(manager, 1.0, 1.0, 60.0, 5.0, 0.0)
    assert manager._mit_gripper_kp == 60.0
    assert manager._mit_gripper_kd == 5.0

    # Zeros revert to the driver's configured gripper gains.
    HardwareManager.send_gripper_mit_cmd(manager, 1.0, 1.0, 0.0, 0.0, 0.0)
    assert manager._mit_gripper_kp is None
    assert manager._mit_gripper_kd is None
