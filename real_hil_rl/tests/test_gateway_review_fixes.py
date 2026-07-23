"""Regression tests for the independent M4 review findings (C1, C2, W1-W5, S2-S4).

Each test would have FAILED against the pre-review gateway and guards one fix. Reuses the
harness from ``test_gateway_core`` (path/msgpack setup, GatewayCore, FakeBridge, helpers).
"""

import os
import re
import time

import numpy as np

from test_gateway_core import (  # noqa: E402  (conftest puts tests/ on sys.path)
    _make_core, _push_frame, _Q_HOME, _next_ep, _wait, GC, GatewayClient)

import realhil.kinematics as K  # noqa: E402

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_GELLO_SETUP = "/home/theo_lab/gello_software/ros2_ur_ws/src/ur_gello_bringup/setup.py"


# --------------------------------------------------------------------------- #
# C1 — launch executable names match gello console_scripts + remaps present
# --------------------------------------------------------------------------- #
def test_launch_executables_match_console_scripts_and_remaps_present():
    with open(os.path.join(_REPO, "ros2", "launch", "hil_bringup.launch.py")) as f:
        launch_src = f.read()

    # executables the launch actually asks ros2 to run
    execs = set(re.findall(r'executable="([^"]+)"', launch_src))
    assert execs, "no executable= entries found in launch"

    # the gello setup.py console_scripts (LEFT of '=')
    scripts = set()
    if os.path.exists(_GELLO_SETUP):
        with open(_GELLO_SETUP) as f:
            for m in re.finditer(r"'([\w]+)\s*=\s*ur_gello_bringup", f.read()):
                scripts.add(m.group(1))
    else:  # fallback to the known set if the submodule isn't checked out here
        scripts = {"gello_publisher", "gello_ur_bridge", "gello_gripper_bridge"}

    # every gello executable the launch runs MUST be an installed console_script...
    gello_execs = {e for e in execs if e.startswith("gello_")}
    assert gello_execs, "launch runs no gello_* executables"
    for e in gello_execs:
        assert e in scripts, "launch executable %r is not a gello console_script %s" % (e, scripts)
    # ...and the buggy *_node module names must NOT be used as executables.
    assert not any(e.endswith("_node") for e in execs), "launch uses a *_node module as executable"

    # the two MANDATORY mux remaps must be present.
    assert '"/gello/joint_states", "/gello/joint_states_human"' in launch_src \
        or "'/gello/joint_states', '/gello/joint_states_human'" in launch_src
    assert "_human" in launch_src and "target_gripper_width_percent" in launch_src


# --------------------------------------------------------------------------- #
# C2 — handover/handback break the executed_action obs-pair (no gap delta stored)
# --------------------------------------------------------------------------- #
def test_handback_does_not_store_human_gap_delta():
    core = _make_core(engage_retry_hz=50.0, freshness_age_ms=1e6)
    core.start()
    try:
        _push_frame(core, _Q_HOME, 1)
        core._seed_drive(_Q_HOME)
        client = GatewayClient(endpoint=core.zmq_endpoint, recv_timeout_ms=3000)
        try:
            # a couple of POLICY steps to establish _q_obs_prev
            _push_frame(core, _Q_HOME + 1e-3, 2)
            client.step(np.zeros(7, np.float32), 0)
            _push_frame(core, _Q_HOME + 2e-3, 3)
            client.step(np.zeros(7, np.float32), 1)

            # TAKE OVER -> HUMAN; the boundary must clear _q_obs_prev.
            core.request_take_over()
            _wait(lambda: core.state == GC.HUMAN, 2.0)
            assert core.state == GC.HUMAN
            assert core._q_obs_prev is None, "handover did not clear obs-pair predecessor"

            # BIG robot motion during the intervention (human drives the arm ~14 cm).
            q_human_end = _Q_HOME + np.array([0.3, -0.2, 0.25, 0.0, 0.0, 0.0])
            core.set_robot_joints(q_human_end, time.time())

            # RETURN -> POLICY; first post-handback step must NOT store the human-gap delta.
            core.request_return()
            _wait(lambda: core.state == GC.POLICY, 2.0)
            assert core.state == GC.POLICY
            assert core._q_obs_prev is None, "handback did not clear obs-pair predecessor"
            _push_frame(core, q_human_end, 20)
            rep = client.step(np.zeros(7, np.float32), 2)
            assert rep["step_valid"] is False, "first post-handback step stored a gap delta"
            assert rep["executed_action"] is None
        finally:
            client.close()
    finally:
        core.stop()


# --------------------------------------------------------------------------- #
# W1 — intervention gripper class reflects the human's grasp, not a stale POLICY class
# --------------------------------------------------------------------------- #
def test_intervention_gripper_class_from_measured_delta():
    core = _make_core()
    core._gripper_class = GC._GRIP_CLOSE  # stale POLICY class = CLOSE(0)
    core.state = GC.HUMAN
    core.set_eef_state({"state": "ENGAGED"})
    # obs 1: gripper closed (grip_pos high, since grip_open_is_low)
    core.set_robot_joints(_Q_HOME, time.time())
    core._grip_obs_prev = 0.5
    core._q_obs_prev = _Q_HOME.copy()
    # obs 2: human OPENED the gripper -> grip_pos drops to 0.1
    grip_now = 0.1
    gcls = core._executed_gripper_class(0.5, grip_now)
    assert gcls == float(GC._GRIP_OPEN), "intervention gripper class not derived as OPEN"
    assert gcls != float(GC._GRIP_CLOSE), "reported the stale POLICY close class"


# --------------------------------------------------------------------------- #
# W2 — policy rotation is BODY-frame: commanded drot == executed_delta rotation
# --------------------------------------------------------------------------- #
def test_policy_rotation_body_frame_roundtrip():
    core = _make_core(v_max_policy=10.0)  # loosen the position governor for the test
    core.set_robot_joints(_Q_HOME, time.time())
    core._seed_drive(_Q_HOME)
    q_before = core._q_cmd.copy()

    # command a pure rotation delta (well under the caps), zero translation.
    drot_cmd = np.array([0.03, -0.02, 0.01])  # rad, body-frame axis-angle
    a = np.zeros(7, np.float32)
    a[3:6] = drot_cmd / core.rot_step_size  # normalized action -> drot_cmd after scaling
    a[6] = 1
    core._apply_policy_action(a)
    q_after = core._q_cmd.copy()
    assert not np.allclose(q_after, q_before), "rotation command produced no motion"

    # executed_delta rotation (body frame R_prev^T R_next) must equal the commanded drot.
    exec7 = K.executed_delta(q_before, q_after, core.step_size, core.rot_step_size)
    drot_exec = exec7[3:6] * core.rot_step_size
    assert np.allclose(drot_exec, drot_cmd, atol=2e-3), (drot_exec, drot_cmd)


def test_base_frame_premultiply_would_fail_roundtrip():
    # Guard: the OLD (buggy) base-frame pre-multiply does NOT round-trip through the
    # body-frame executed_delta (proves the test actually discriminates the fix).
    from ros2 import gateway_core as _gc  # noqa
    q0 = _Q_HOME
    R0 = K.fk(q0)[:3, :3]
    drot = np.array([0.03, -0.02, 0.01])
    R_body = R0 @ _gc._aa_to_R(drot)
    R_base = _gc._aa_to_R(drot) @ R0
    aa_body = K.rotmat_to_axis_angle(R0.T @ R_body)
    aa_base = K.rotmat_to_axis_angle(R0.T @ R_base)
    assert np.allclose(aa_body, drot, atol=1e-9)
    assert not np.allclose(aa_base, drot, atol=1e-3)


# --------------------------------------------------------------------------- #
# W3 — no gripper actuation from bring-up before a real command / reset
# --------------------------------------------------------------------------- #
def test_gripper_mux_silent_until_first_command():
    core = _make_core()
    core.set_robot_joints(_Q_HOME, time.time())
    core._seed_drive(_Q_HOME)  # drive seeded, but no gripper command yet
    core.state, core.mux_source = GC.POLICY, GC.SRC_POLICY
    jt, gp = core.publish_tick()
    assert jt is not None and gp is None, "gripper actuated (0.0=CLOSE) before any command"
    # after a real gripper command the mux publishes.
    core._set_gripper_class(GC._GRIP_OPEN)
    jt, gp = core.publish_tick()
    assert gp == 100.0


# --------------------------------------------------------------------------- #
# W4 — state[6] tracks MEASURED gripper, not commanded
# --------------------------------------------------------------------------- #
def test_state6_tracks_measured_not_commanded():
    core = _make_core()
    core.set_robot_joints(_Q_HOME, time.time())
    core._set_gripper_class(GC._GRIP_CLOSE)  # commanded pct -> 0.0
    core.set_camera(2, b"j", 1, time.time())
    core.set_camera(1, b"j", 1, time.time())
    # measured says the gripper is actually OPEN at 15% (grasp physically failed).
    core.set_gripper_position(15.0)
    st = core._obs_snapshot["state"]
    assert abs(float(st[6]) - 0.15) < 1e-6, "state[6] not the measured position"
    assert abs(float(st[6]) - 0.0) > 0.1, "state[6] followed the commanded value"


# --------------------------------------------------------------------------- #
# W5 — freshness skew uses capture stamps (stale republished frame is rejected)
# --------------------------------------------------------------------------- #
def test_freshness_skew_rejects_stale_capture_stamp():
    core = _make_core(freshness_skew_ms=50.0, freshness_age_ms=1e6)
    now = time.time()
    # cam1 carries a CAPTURE stamp 0.3 s old (a republished stale frame) while the joints
    # and cam2 are current -> skew 300 ms > 50 ms -> not fresh.
    core.set_robot_joints(_Q_HOME, now)
    core.set_camera(2, b"j", 5, now)
    core.set_camera(1, b"j", 6, now - 0.3)
    assert core._freshness_ok(core._obs_snapshot) is False
    # all-consistent capture stamps -> fresh.
    core.set_camera(1, b"j", 7, now)
    assert core._freshness_ok(core._obs_snapshot) is True


# --------------------------------------------------------------------------- #
# S2 — IK seed re-anchored to the committed (envelope-clipped) joints
# --------------------------------------------------------------------------- #
def test_ik_seed_tracks_committed_after_envelope_clip():
    # tight envelope so the clip actually bites the solved joints.
    lo = _Q_HOME - 0.02
    hi = _Q_HOME + 0.02
    core = _make_core(v_max_policy=10.0, joint_envelope=(lo, hi))
    core.set_robot_joints(_Q_HOME, time.time())
    core._seed_drive(_Q_HOME)
    core._apply_policy_action(np.array([1, 1, 0, 0, 0, 0, 1], np.float32))
    assert np.allclose(core.ik.q_prev, core._q_cmd), "IK seed drifted from committed command"


# --------------------------------------------------------------------------- #
# S3 — events latched across invalid ticks (operator SUCCESS not lost)
# --------------------------------------------------------------------------- #
def test_events_latched_across_invalid_tick():
    core = _make_core(freshness_age_ms=1e6)
    core.start()
    try:
        _push_frame(core, _Q_HOME, 1)
        _push_frame(core, _Q_HOME + 1e-3, 2)
        client = GatewayClient(endpoint=core.zmq_endpoint, recv_timeout_ms=3000)
        try:
            client.step(np.zeros(7, np.float32), 0)  # establish predecessor
            # operator posts SUCCESS while the bridge is PAUSED (an invalid tick).
            core.state = GC.PAUSED
            core.post_event("success", True)
            _push_frame(core, _Q_HOME + 2e-3, 3)
            rep = client.step(np.zeros(7, np.float32), 1)
            assert rep["step_valid"] is False
            assert rep["events"]["success"] is False, "event delivered on an invalid tick"
            # back to POLICY (valid) -> the latched event is finally delivered.
            core.state = GC.POLICY
            _push_frame(core, _Q_HOME + 3e-3, 4)
            rep = client.step(np.zeros(7, np.float32), 2)
            assert rep["step_valid"] is True
            assert rep["events"]["success"] is True, "latched event was lost"
        finally:
            client.close()
    finally:
        core.stop()


# --------------------------------------------------------------------------- #
# A — software E-STOP: arbiter PAUSED immediately + bridge ~/pause called
# --------------------------------------------------------------------------- #
def test_estop_pauses_arbiter_and_bridge():
    core = _make_core(engage_retry_hz=50.0)
    core.start()
    try:
        core.set_robot_joints(_Q_HOME, time.time())
        core._seed_drive(_Q_HOME)
        assert core.state == GC.POLICY
        core.request_estop()
        # PAUSED is set synchronously so the mux stops publishing this very tick.
        assert core.state == GC.PAUSED
        jt, gp = core.publish_tick()
        assert jt is None and gp is None, "mux still published after estop"
        # the arbiter thread pauses the bridge.
        _wait(lambda: "pause" in core._bridge.calls, 2.0)
        assert "pause" in core._bridge.calls, "estop did not call bridge ~/pause"
    finally:
        core.stop()


def test_estop_disengages_if_intervening():
    core = _make_core(engage_retry_hz=50.0)
    core.start()
    try:
        core.set_robot_joints(_Q_HOME, time.time())
        core._seed_drive(_Q_HOME)
        core.request_take_over()
        _wait(lambda: core.state == GC.HUMAN, 2.0)
        assert core.state == GC.HUMAN and core._is_engaged()
        core.request_estop()
        assert core.state == GC.PAUSED
        _wait(lambda: "eef_disengage" in core._bridge.calls, 2.0)
        assert "eef_disengage" in core._bridge.calls, "estop mid-intervention did not disengage"
    finally:
        core.stop()


# --------------------------------------------------------------------------- #
# B — ~/state payload carries the bridge reject_reason + keeps original fields
# --------------------------------------------------------------------------- #
def test_status_payload_includes_reject_reason_and_original_fields():
    core = _make_core()
    core.set_eef_state({"state": "BOOTSTRAP", "reject_reason": "hold GELLO still…",
                        "sigma_min": 0.09, "joint_gap": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0]})
    p = core.status_payload()
    # new engage-gate telemetry for the UI
    assert p["reject_reason"] == "hold GELLO still…"
    assert p["sigma_min"] == 0.09
    assert p["eef_state"]["state"] == "BOOTSTRAP"
    assert p["joint_gap"] is not None
    # original fields the M5 relay depends on are preserved
    for k in ("gateway_state", "mux_source", "engaged"):
        assert k in p


# --------------------------------------------------------------------------- #
# S4 — reset glide window keeps steps invalid until the arm reaches fixed_reset
# --------------------------------------------------------------------------- #
def test_reset_glide_window_masks_until_settled():
    reset_q = _Q_HOME + 0.5
    core = _make_core(engage_retry_hz=50.0, freshness_age_ms=1e6,
                      fixed_reset_joint_positions=reset_q, reset_settle_timeout_s=30.0)
    core.start()
    try:
        # robot still far from the reset target
        _push_frame(core, _Q_HOME, 1)
        client = GatewayClient(endpoint=core.zmq_endpoint, recv_timeout_ms=5000)
        try:
            client.reset()  # triggers the glide window
            assert core._glide_goal is not None
            # arm still gliding (far from reset_q) -> steps masked invalid even in POLICY.
            _push_frame(core, _Q_HOME + 0.1, 2)
            rep = client.step(np.zeros(7, np.float32), 0)
            assert rep["step_valid"] is False, "glide motion was stored as valid"
            # arm reaches the reset target -> window closes -> steps valid again.
            core.set_robot_joints(reset_q, time.time())
            _push_frame(core, reset_q, 3)
            client.step(np.zeros(7, np.float32), 1)          # predecessor at settled pose
            _push_frame(core, reset_q + 1e-3, 4)
            rep = client.step(np.zeros(7, np.float32), 2)
            assert rep["step_valid"] is True, "steps still masked after settling"
        finally:
            client.close()
    finally:
        core.stop()
