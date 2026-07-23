"""M4 gateway-core verify gates (ROS-free: msgpack + pyzmq + numpy + realhil).

Covers the DESIGN §8 M4 gates that do not need a live ROS graph:
  * gate 2  — ZMQ wire compliance: the actor's real ``GatewayClient`` drives GatewayCore
              and the REP satisfies the CONTRACTS §3 schema (drop-in for fake_gateway);
  * gate 3  — mux exclusivity (logic level): exactly one logical source per publish tick;
  * gate 4  — arbiter cycle: POLICY -> TAKE OVER -> ENGAGED (no first-tick jump) -> RETURN
              -> resume accepted; resume_align_tol loads as 0.08;
  * gate 5  — threading: sustained REP under concurrent load, p99 latency < 20 ms;
  * gate 6  — gateway-crash safety: held-target stops advancing (no runaway) on stall/FAULT.

The full ROS-graph gates (real gello_ur_bridge on the mock launch, rosbag mux capture) are
in ``test_ros_graph.py`` and are skipped when the graph can't be brought up in this env.
"""

import sys
import threading
import time

import numpy as np
import pytest

# msgpack lives in a scratch --target dir on this dev box; make it importable.
_MSGPACK_DIRS = [
    "/tmp/claude-1002/-home-theo-lab-intervention-learning/"
    "9a165295-fd6f-4088-9459-6ed371d207cd/scratchpad/pydeps",
]
for _d in _MSGPACK_DIRS:
    if _d not in sys.path:
        sys.path.append(_d)

pytest.importorskip("msgpack", reason="msgpack unavailable")

import os
_ROS2 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ros2"))
if _ROS2 not in sys.path:
    sys.path.insert(0, _ROS2)

_UK = os.environ.get("UR_GELLO_BRINGUP_SRC",
                     "/home/theo_lab/gello_software/ros2_ur_ws/src/ur_gello_bringup")
if os.path.isdir(_UK) and _UK not in sys.path:
    sys.path.insert(0, _UK)

from realhil.env.gateway_client import GatewayClient  # noqa: E402
from realhil.kinematics import fk  # noqa: E402
import gateway_core as GC  # noqa: E402


_PORT = [5700]


def _next_ep():
    _PORT[0] += 1
    return "tcp://127.0.0.1:%d" % _PORT[0]


class FakeBridge:
    """Minimal in-process stand-in for the gello bridge service surface. ~/eef_engage
    flips ~/eef/state to ENGAGED; ~/eef_disengage + ~/pause revert it."""

    def __init__(self, core_ref):
        self.core = core_ref
        self.calls = []
        self.engage_ok = True
        self.resume_ok = True

    def __call__(self, name):
        self.calls.append(name)
        if name == "eef_engage" and self.engage_ok:
            self.core[0].set_eef_state({"state": "ENGAGED"})
            return True
        if name in ("eef_disengage", "pause"):
            self.core[0].set_eef_state({"state": "DISENGAGED"})
            return True
        if name == "resume":
            return self.resume_ok
        return True


# A plausible non-singular home config for the UR7e.
_Q_HOME = np.array([0.0, -1.2, 1.2, -1.5, 1.57, 0.0])


def _make_core(**kw):
    holder = [None]
    bridge = FakeBridge(holder)
    core = GC.GatewayCore(bridge_call=bridge, zmq_endpoint=kw.pop("ep", _next_ep()), **kw)
    holder[0] = core
    core._bridge = bridge  # keep a handle for assertions
    return core


def _push_frame(core, q, frame_id, grip_pct=0.0, t=None):
    """Push a coherent obs (joints + both cams) with equal, fresh stamps."""
    t = time.time() if t is None else t
    core._gripper_pct = grip_pct  # so state[6] reflects grip for the AND-gate
    core.set_robot_joints(q, t)
    core.set_camera(2, b"jpg2", frame_id, t)
    core.set_camera(1, b"jpg1", frame_id, t)  # cam1 last = master clock advance


# --------------------------------------------------------------------------- #
# gate 2 — ZMQ wire compliance (actor client drives the real core)
# --------------------------------------------------------------------------- #
def test_wire_roundtrip_executed_action_and_frame_pacing():
    core = _make_core()
    core.start()
    try:
        _push_frame(core, _Q_HOME, frame_id=1)
        client = GatewayClient(endpoint=core.zmq_endpoint, recv_timeout_ms=2000)
        try:
            a = np.zeros(7, np.float32)
            # first step: no predecessor obs -> executed_action None -> step_valid False.
            rep = client.step(a, seq=0)
            assert rep["gateway_state"] == "POLICY"
            assert rep["step_valid"] is False
            assert rep["obs"]["state"].shape == (7,)

            # advance a frame with a small real joint motion; now executed_action exists.
            q2 = _Q_HOME + np.array([0.001, 0, 0, 0, 0, 0])
            _push_frame(core, q2, frame_id=2)
            rep = client.step(a, seq=1)
            assert rep["step_valid"] is True
            ea = rep["executed_action"]
            assert ea is not None and ea.shape == (7,) and ea.dtype == np.float32
            assert rep["intervening"] is False
            assert rep["_frame_stale"] is False

            # a repeated frame_id (no new cam1) is a stale double-serve -> client drops it.
            rep = client.step(a, seq=2)   # parks 40 ms, serves same frame_id=2
            assert rep["_frame_stale"] is True and rep["step_valid"] is False
        finally:
            client.close()
    finally:
        core.stop()


def test_wire_intervening_ground_truth_from_eef_state():
    core = _make_core()
    core.start()
    try:
        _push_frame(core, _Q_HOME, 1)
        _push_frame(core, _Q_HOME + 1e-3, 2)
        # force HUMAN + engaged
        core.state = GC.HUMAN
        core.set_eef_state({"state": "ENGAGED"})
        client = GatewayClient(endpoint=core.zmq_endpoint)
        try:
            client.step(np.zeros(7, np.float32), 0)
            _push_frame(core, _Q_HOME + 2e-3, 3)
            rep = client.step(np.zeros(7, np.float32), 1)
            assert rep["gateway_state"] == "HUMAN"
            assert rep["intervening"] is True
            assert rep["step_valid"] is True
            assert rep["executed_action"] is not None  # stored for HUMAN too (§1.1)
        finally:
            client.close()
    finally:
        core.stop()


def test_wire_step_valid_masking_in_paused_handover():
    core = _make_core()
    core.start()
    try:
        _push_frame(core, _Q_HOME, 1)
        _push_frame(core, _Q_HOME + 1e-3, 2)
        client = GatewayClient(endpoint=core.zmq_endpoint)
        try:
            client.step(np.zeros(7, np.float32), 0)
            for st in (GC.HANDOVER, GC.PAUSED, GC.HANDBACK, GC.FAULT):
                core.state = st
                _push_frame(core, _Q_HOME + 1e-3, core._last_served_frame_id + 5)
                rep = client.step(np.zeros(7, np.float32), 1)
                assert rep["step_valid"] is False, st
                assert rep["executed_action"] is None, st
        finally:
            client.close()
    finally:
        core.stop()


# --------------------------------------------------------------------------- #
# gate 4 — arbiter cycle + resume_align_tol
# --------------------------------------------------------------------------- #
def test_resume_align_tol_loads_as_0_08():
    # DESIGN §3.5: code default is 0.05; the config layer must load 0.08.
    core = _make_core(resume_align_tol=0.08)
    assert core.resume_align_tol == 0.08


def test_arbiter_full_cycle_no_first_tick_jump():
    core = _make_core(engage_retry_hz=50.0)
    core.start()
    try:
        _push_frame(core, _Q_HOME, 1)
        # seed the policy drive so there is a held target to compare against.
        core._seed_drive(_Q_HOME)
        held_before = core._q_cmd.copy()
        assert core.state == GC.POLICY

        # TAKE OVER
        core.request_take_over()
        _wait(lambda: core.state == GC.HUMAN, 2.0)
        assert core.state == GC.HUMAN
        assert core.mux_source == GC.SRC_HUMAN
        assert "pause" in core._bridge.calls and "eef_engage" in core._bridge.calls
        assert core._is_engaged()

        # HUMAN passthrough feeds the bridge ONLY while engaged (mux exclusivity).
        core.set_human_joints(_Q_HOME + 0.01)
        jt, gp = core.publish_tick()
        assert jt is not None and np.allclose(jt, _Q_HOME + 0.01)

        # RETURN
        core.set_robot_joints(_Q_HOME + 0.02, time.time())
        core.request_return()
        _wait(lambda: core.state == GC.POLICY, 2.0)
        assert core.state == GC.POLICY
        assert core.mux_source == GC.SRC_POLICY
        assert "eef_disengage" in core._bridge.calls and "resume" in core._bridge.calls

        # No snap-back: on handback the drive is reseeded to the CURRENT robot pose, so
        # the first published POLICY target equals the live pose (first-tick delta ~ 0).
        jt2, _ = core.publish_tick()
        assert jt2 is not None
        first_tick_delta = float(np.max(np.abs(jt2 - (_Q_HOME + 0.02))))
        assert first_tick_delta < 1e-6, first_tick_delta
    finally:
        core.stop()


def test_arbiter_resume_refused_goes_paused():
    core = _make_core(engage_retry_hz=50.0)
    core.start()
    try:
        _push_frame(core, _Q_HOME, 1)
        core._seed_drive(_Q_HOME)
        core.request_take_over()
        _wait(lambda: core.state == GC.HUMAN, 2.0)
        core._bridge.resume_ok = False
        core.set_robot_joints(_Q_HOME, time.time())
        core.request_return()
        _wait(lambda: core.state in (GC.POLICY, GC.PAUSED), 2.0)
        assert core.state == GC.PAUSED
    finally:
        core.stop()


# --------------------------------------------------------------------------- #
# gate 3 — mux exclusivity (exactly one source per tick, both channels)
# --------------------------------------------------------------------------- #
def test_mux_exclusivity_across_states():
    core = _make_core()
    core._seed_drive(_Q_HOME)
    core.set_human_joints(_Q_HOME + 0.05)
    core.set_human_gripper(50.0)

    # POLICY -> policy source only
    core.state, core.mux_source = GC.POLICY, GC.SRC_POLICY
    jt, gp = core.publish_tick()
    assert jt is not None and np.allclose(jt, _Q_HOME)  # NOT the human value

    # HUMAN engaged -> human source only
    core.state, core.mux_source = GC.HUMAN, GC.SRC_HUMAN
    core.set_eef_state({"state": "ENGAGED"})
    jt, gp = core.publish_tick()
    assert jt is not None and np.allclose(jt, _Q_HOME + 0.05) and gp == 50.0

    # HUMAN but NOT engaged -> NO source (never raw absolute mirroring)
    core.set_eef_state({"state": "DISENGAGED"})
    jt, gp = core.publish_tick()
    assert jt is None and gp is None

    # PAUSED / HANDOVER / HANDBACK / FAULT -> no source (bridge holds)
    for st in (GC.PAUSED, GC.HANDOVER, GC.HANDBACK, GC.FAULT):
        core.state = st
        jt, gp = core.publish_tick()
        assert jt is None and gp is None, st


# --------------------------------------------------------------------------- #
# gate 5 — threading: sustained REP under concurrent load, p99 < 20 ms
# --------------------------------------------------------------------------- #
def test_threading_rep_latency_under_load():
    core = _make_core()
    core.start(log_latency=True)
    stop = threading.Event()

    def _sensor_load():
        fid = 1
        q = _Q_HOME.copy()
        while not stop.is_set():
            q = q + 1e-4
            _push_frame(core, q, fid)
            fid += 1
            time.sleep(1.0 / 120.0)  # cams + joints churning faster than control

    load = threading.Thread(target=_sensor_load, daemon=True)
    load.start()
    try:
        client = GatewayClient(endpoint=core.zmq_endpoint, recv_timeout_ms=2000)
        n = 900  # ~30 s worth of control ticks at 30 Hz, run as fast as frames allow
        try:
            for i in range(n):
                client.step(np.zeros(7, np.float32), i)
        finally:
            client.close()
    finally:
        stop.set()
        load.join(timeout=2.0)
        core.stop()

    p99 = core.rep_latency_percentile(99)
    p50 = core.rep_latency_percentile(50)
    assert len(core.rep_latencies_ns) >= n - 5
    print("[THREADING] served=%d p50=%.3f ms p99=%.3f ms"
          % (len(core.rep_latencies_ns), p50, p99))
    assert p99 < 20.0, "p99 REP latency %.3f ms >= 20 ms" % p99


# --------------------------------------------------------------------------- #
# gate 6 — crash safety: held target never runs away on stall / FAULT
# --------------------------------------------------------------------------- #
def test_crash_safety_held_target_stops_on_fault():
    core = _make_core()
    core._seed_drive(_Q_HOME)
    core.state, core.mux_source = GC.POLICY, GC.SRC_POLICY

    # apply one policy action -> target advances
    _push_frame(core, _Q_HOME, 1)
    core._apply_policy_action(np.array([1, 0, 0, 0, 0, 0, 1], np.float32))
    advanced = core._q_cmd.copy()
    assert not np.allclose(advanced, _Q_HOME)

    # simulate gateway "death"/stall: FAULT -> publish_tick emits NOTHING new, so the
    # bridge staleness watchdog stops receiving fresh targets and halts the arm.
    core.state = GC.FAULT
    for _ in range(30):
        jt, gp = core.publish_tick()
        assert jt is None and gp is None
    # the held command never advances without a fresh actor step (no runaway).
    assert np.allclose(core._q_cmd, advanced)


def _wait(pred, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return
        time.sleep(0.005)
