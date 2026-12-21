"""Hardware-free process-stop credential and cancellation races."""
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest

from cri.topstar import (
    TopstarController, TopstarMotionError, TopstarProcessInterrupted,
    TopstarSDKError, TopstarStateError, TopstarTargetError, TopstarTimeoutError,
)
from test_topstar_controller import FakeX5
from test_topstar_servo import ServoX5


@pytest.fixture
def pair():
    sdk = FakeX5()
    arm = TopstarController(sdk=sdk, euler_axes="sxyz", move_timeout=1,
                            state_timeout=.1, joint_limits=[[-180, 180]] * 6)
    try:
        arm.prepare_motion()
        sdk.calls.clear()
        yield arm, sdk
    finally:
        sdk.fail.clear()
        arm.close()


def assert_locked(arm, ticket):
    with pytest.raises(TopstarStateError):
        arm.acknowledge_process_stop(ticket)
    with pytest.raises(TopstarStateError, match="latched"):
        arm.move_joints([0.] * 6)


def test_ticket_is_unique_single_use_and_acknowledges_only_via_feedback(pair):
    arm, sdk = pair
    first = arm.interrupt_process()
    assert first is not None
    assert [name for name, *_ in sdk.calls[:3]] == ["abort", "wait_cmd_send_done", "get_all_system_state"]
    with pytest.raises(TopstarStateError):
        arm.acknowledge_process_stop(object())
    with ThreadPoolExecutor(1) as pool, pytest.raises(TopstarStateError):
        pool.submit(arm.acknowledge_process_stop, first).result(timeout=1)
    sdk.joints = sdk.Joint(j4=30.)
    sdk.point.pose.x = 299.
    sdk.calls.clear()
    arm.acknowledge_process_stop(first)
    assert [name for name, *_ in sdk.calls] == [
        "get_all_system_state", "get_cjoint", "get_wpoint", "get_all_system_state"]
    np.testing.assert_allclose(arm.commanded_joint_angles, arm.joint_angles)
    np.testing.assert_allclose(arm.commanded_pose, arm.pose)
    with pytest.raises(TopstarStateError):
        arm.acknowledge_process_stop(first)
    sdk.default_move_state = 1
    arm.move_linear(arm.pose)
    second = arm.interrupt_process()
    assert second is not None and second is not first
    assert_locked(arm, first)
    arm.acknowledge_process_stop(second)


def test_watchdog_cancels_blocking_move_without_a_second_abort(pair):
    arm, sdk = pair
    sdk.default_move_state = 0

    def watchdog():
        assert sdk.submitted.wait(timeout=1)
        return arm.interrupt_process()

    with ThreadPoolExecutor(1) as pool:
        ticket = pool.submit(watchdog)
        with pytest.raises(TopstarProcessInterrupted) as interrupted:
            arm.move_joints([2.] * 6)
    assert interrupted.value.ticket is ticket.result() and ticket.result() is not None
    assert len(sdk.named("abort")) == 1 and not arm.last_motion_completed
    with pytest.raises(TopstarStateError):
        _ = arm.commanded_pose
    arm.acknowledge_process_stop(ticket.result())


@pytest.mark.parametrize("phase", ["move_state_callback", "wait_callback"])
def test_process_stop_during_completion_invalidates_the_motion(pair, phase):
    arm, sdk = pair
    tickets = []

    def stop():
        tickets.append(arm.interrupt_process())
        with pytest.raises(TopstarStateError, match="command is active"):
            arm.acknowledge_process_stop(tickets[0])

    setattr(sdk, phase, stop)
    with pytest.raises(TopstarProcessInterrupted) as exc:
        arm.move_linear(arm.pose)
    assert tickets == [exc.value.ticket] and tickets[0] is not None
    assert len(sdk.named("abort")) == 1
    arm.acknowledge_process_stop(tickets[0])


@pytest.mark.parametrize("method", ["abort", "stop", "disable_servo", "interrupt_process", "close"])
def test_other_stop_irrevocably_invalidates_ticket(pair, method):
    arm, sdk = pair
    ticket = arm.interrupt_process()
    assert getattr(arm, method)() is None
    if method == "close":
        arm.connect()
    assert_locked(arm, ticket)
    assert arm.interrupt_process() is None
    assert sdk.named("abort")


@pytest.mark.parametrize("method", ["abort", "stop", "disable_servo"])
def test_earlier_stop_cannot_be_acknowledged_by_later_process_monitor(pair, method):
    arm, sdk = pair
    getattr(arm, method)()
    sdk.calls.clear()
    assert arm.interrupt_process() is None
    assert sdk.calls[0][0] == "abort"
    assert_locked(arm, None)


def test_no_ticket_before_prepare_or_during_native_servo():
    sdk = ServoX5()
    with TopstarController(sdk=sdk, euler_axes="sxyz") as arm:
        assert arm.interrupt_process() is None
        arm.prepare_motion()
        arm.prepare_servo()
        assert arm.interrupt_process() is None
        assert_locked(arm, None)


@pytest.mark.parametrize("field, value", [
    ("link", 0), ("alarm", 1), ("mode", 3), ("enable", 0), ("remote", 1),
    ("rgm_state", 1), ("state", 2), ("state", 1), ("in_pos", 0), ("cmd_queue", 1),
])
def test_transient_cabinet_change_cannot_be_cleared_by_ticket(pair, field, value):
    arm, sdk = pair
    ticket = arm.interrupt_process()
    baseline = getattr(sdk.state, field)
    setattr(sdk.state, field, value)
    _ = arm.system_state
    setattr(sdk.state, field, baseline)
    assert_locked(arm, ticket)
    assert not sdk.named("enable_servo") and not sdk.named("set_system_mode")


@pytest.mark.parametrize("field, value", [("alarm", 1), ("mode", 3), ("enable", 0), ("remote", 1)])
def test_native_abort_always_precedes_eligibility_check(pair, field, value):
    arm, sdk = pair
    setattr(sdk.state, field, value)
    assert arm.interrupt_process() is None
    assert sdk.calls[0][0] == "abort"
    assert_locked(arm, None)


@pytest.mark.parametrize("operation", ["abort", "wait_cmd_send_done", "get_all_system_state"])
def test_inconclusive_native_stop_raises_and_remains_latched(pair, operation):
    arm, sdk = pair
    sdk.fail[operation] = OSError("failed")
    with pytest.raises(TopstarSDKError):
        arm.interrupt_process()
    sdk.fail.clear()
    assert arm.interrupt_process() is None
    assert_locked(arm, None)


def test_interrupted_motion_preserves_sdk_failure_and_stop_error(pair):
    arm, sdk = pair
    tickets = []

    def stop_then_fail():
        tickets.append(arm.interrupt_process())
        sdk.fail["abort"] = OSError("abort failed")
        raise OSError("connection lost")

    sdk.wait_callback = stop_then_fail
    with pytest.warns(RuntimeWarning), pytest.raises(TopstarSDKError, match="connection lost") as exc:
        arm.move_linear(arm.pose)
    assert isinstance(exc.value.stop_error, TopstarSDKError)
    assert_locked(arm, tickets[0])


def test_out_of_bounds_feedback_or_second_stop_during_ack_never_unlatches(pair, monkeypatch):
    arm, sdk = pair
    ticket = arm.interrupt_process()
    sdk.joints.j4 = 181
    with pytest.raises(TopstarTargetError):
        arm.acknowledge_process_stop(ticket)
    sdk.joints.j4 = 0
    assert_locked(arm, ticket)
    arm.prepare_motion()
    ticket = arm.interrupt_process()
    get_point = sdk.get_wpoint

    def concurrent_stop(handle):
        arm.stop()
        return get_point(handle)

    monkeypatch.setattr(sdk, "get_wpoint", concurrent_stop)
    assert_locked(arm, ticket)


def test_no_ticket_after_concurrent_or_unconfirmed_stop(pair, monkeypatch):
    arm, sdk = pair
    first_read = threading.Event()
    read = sdk.get_all_system_state

    def observe(handle):
        state = read(handle)
        state.in_pos = 0
        first_read.set()
        return state

    monkeypatch.setattr(sdk, "get_all_system_state", observe)
    with ThreadPoolExecutor(1) as pool:
        stop = pool.submit(arm.interrupt_process)
        assert first_read.wait(timeout=1)
        monkeypatch.setattr(sdk, "get_all_system_state", read)
        arm.abort()
        assert stop.result(timeout=1) is None
    assert_locked(arm, None)
    arm.prepare_motion()
    monkeypatch.setattr(sdk, "get_all_system_state", observe)
    with pytest.raises(TopstarTimeoutError):
        arm.interrupt_process()
    assert_locked(arm, None)


def test_missing_command_is_never_a_process_interruption(pair):
    arm, sdk = pair
    sdk.default_move_state = 2
    with pytest.raises(TopstarMotionError, match="was not found"):
        arm.move_linear(arm.pose)
    assert arm.interrupt_process() is None
    assert_locked(arm, None)


def test_stop_queued_during_final_feedback_read_prevents_acknowledgement(pair, monkeypatch):
    arm, sdk = pair
    ticket = arm.interrupt_process()
    queued = threading.Event()
    observe = sdk.get_all_system_state
    send = arm._send_halt
    reads = []

    def send_halt(*args):
        queued.set()
        return send(*args)

    def feedback(handle):
        reads.append(handle)
        if len(reads) == 2:
            pool.submit(arm.stop)
            assert queued.wait(timeout=1)
        return observe(handle)

    monkeypatch.setattr(arm, "_send_halt", send_halt)
    monkeypatch.setattr(sdk, "get_all_system_state", feedback)
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(TopstarStateError, match="invalidated"):
            arm.acknowledge_process_stop(ticket)
    assert len(sdk.named("stop")) == 1
    assert_locked(arm, ticket)


def test_observed_status_or_feedback_error_before_process_stop_prevents_ticket(pair):
    arm, sdk = pair
    sdk.state.mode = 3
    _ = arm.system_state
    sdk.state.mode = 100
    assert arm.interrupt_process() is None
    arm.prepare_motion()
    sdk.fail["get_cjoint"] = OSError("lost communication")
    with pytest.raises(TopstarSDKError):
        _ = arm.joint_angles
    sdk.fail.clear()
    assert arm.interrupt_process() is None
    assert_locked(arm, None)


def test_cabinet_alarm_and_link_loss_survive_process_abort(pair):
    arm, sdk = pair
    sdk.state.alarm = 1
    assert arm.interrupt_process() is None
    assert sdk.state.alarm == 1
    assert_locked(arm, None)
    sdk.state.alarm = 0
    arm.prepare_motion()
    sdk.state.link = 0
    with pytest.raises(TopstarStateError, match="link"):
        arm.interrupt_process()
    sdk.state.link = 1
    assert_locked(arm, None)
