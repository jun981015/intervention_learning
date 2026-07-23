"""M5 status-relay verify: the relay folds gateway (ROS) + bridge-eef (ROS) + actor-stats
(ZMQ PUB, msgpack) into one ``/hil_status``.

Evidences:
  * the relay surfaces the bridge engage/reject reason M4's ``/hil_gateway/state`` does not
    republish (gap closed by reading the bridge telemetry TOPIC — never a bridge service);
  * the relay SUBs the actor's NON-ROS ZMQ PUB status socket (M3), non-blocking, and folds
    its fields in — while still merging M4's gateway state;
  * the relayed ``phase`` / ``pending_success_deadline`` drive the UI's structural
    NEEDS_LABEL gate + the §5 PENDING_SUCCESS veto countdown end-to-end.

ROS-free merge is covered in test_ui_core; here we exercise the live wiring.
"""

import json
import os
import sys
import threading
import time

import pytest

# msgpack lives in a scratch --target dir on this dev box (same as the M4 tests).
_MSGPACK = ("/tmp/claude-1002/-home-theo-lab-intervention-learning/"
            "9a165295-fd6f-4088-9459-6ed371d207cd/scratchpad/pydeps")
if _MSGPACK not in sys.path:
    sys.path.append(_MSGPACK)

_ROS2 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ros2"))
if _ROS2 not in sys.path:
    sys.path.insert(0, _ROS2)

import hil_ui_core as UC  # noqa: E402

rclpy = pytest.importorskip("rclpy", reason="rclpy unavailable")
pytest.importorskip("msgpack", reason="msgpack unavailable")
zmq = pytest.importorskip("zmq", reason="pyzmq unavailable")

import hil_status_relay_node as RELAY  # noqa: E402
from realhil.env.gateway_client import pack  # noqa: E402


def free_port():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait(pred, timeout=6.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.02)
    return None


def test_relay_merges_actor_zmq_and_gateway_ros():
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import String

    # --- fake actor ZMQ PUB (non-ROS, msgpack) ---
    ep = "tcp://127.0.0.1:%d" % free_port()
    ctx = zmq.Context.instance()
    actor_pub = ctx.socket(zmq.PUB)
    actor_pub.setsockopt(zmq.LINGER, 0)
    actor_pub.bind(ep)

    deadline = time.time() + 3.0
    actor_msg = pack({
        "episode": 4, "step": 120, "phase": UC.PH_PENDING_SUCCESS,
        "reward_prob": 0.83, "grip_pos": 0.12, "actor_hz": 29.4,
        "pending_success_deadline": deadline,
        "learner": {"online_buf": 500, "offline_buf": 21524,
                    "update_count": 88, "last_push_t": 0.0},
    })

    rclpy.init()
    relay_node = rclpy.create_node("hil_status_relay")
    RELAY.StatusRelay(relay_node, rate_hz=20.0, actor_status_zmq_endpoint=ep)

    src = rclpy.create_node("src")
    gw_pub = src.create_publisher(String, UC.TOPIC_GATEWAY_STATE, 10)
    eef_pub = src.create_publisher(String, UC.TOPIC_BRIDGE_EEF_STATE, 10)

    sink = rclpy.create_node("sink")
    last = {}
    sink.create_subscription(
        String, UC.TOPIC_HIL_STATUS, lambda m: last.update(json.loads(m.data)), 10)

    ex = MultiThreadedExecutor()
    for n in (relay_node, src, sink):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    try:
        def _pub():
            g = String(); g.data = json.dumps(
                {"gateway_state": "PAUSED", "mux_source": "POLICY", "engaged": False})
            gw_pub.publish(g)
            e = String(); e.data = json.dumps(
                {"state": "DISENGAGED", "reject_reason": "hold GELLO still",
                 "sigma_min": 0.09})
            eef_pub.publish(e)
            actor_pub.send(actor_msg)  # PUB is slow-joiner: keep sending until SUB catches up

        # actor field arrives over ZMQ -> proves the SUB path.
        got = _wait(lambda: (_pub(), last.get("actor", {}).get("phase"))[1], 6.0)
        assert got == UC.PH_PENDING_SUCCESS, last

        sm = UC.StatusModel(last)
        # gateway (ROS) + bridge reject reason (ROS) + actor (ZMQ) all merged.
        assert sm.gateway_state == "PAUSED"
        assert sm.reject_reason == "hold GELLO still"
        assert sm.episode == 4 and sm.step == 120
        assert abs(sm.reward_prob - 0.83) < 1e-6
        assert sm.learner.get("offline_buf") == 21524
        assert abs(sm.pending_success_deadline - deadline) < 1e-3

        # --- the relayed phase/deadline drive the UI machines end-to-end ---
        ctrl = UC.UiController()
        ctrl.ingest(last, deadline - 2.0)  # 2 s before the veto deadline
        specs = ctrl.button_specs(deadline - 2.0)
        assert specs["FP_VETO"].enabled                       # PENDING_SUCCESS -> armed
        assert abs(ctrl.veto_countdown(deadline - 2.0) - 2.0) < 1e-6
        assert not specs["TAKE_OVER"].enabled                 # blocked during the hold

        # NEEDS_LABEL from a later actor message must gate TAKE OVER until labeled.
        needs = UC.merge_status(
            gateway={"gateway_state": "POLICY"},
            actor={"episode": 5, "phase": UC.PH_NEEDS_LABEL})
        ctrl.ingest(needs, deadline + 5.0)
        assert ctrl.label_outstanding()
        assert not ctrl.button_specs(deadline + 5.0)["TAKE_OVER"].enabled
    finally:
        ex.shutdown()
        for n in (relay_node, src, sink):
            n.destroy_node()
        rclpy.shutdown()
        th.join(timeout=2.0)
        actor_pub.close(linger=0)


def test_relay_runs_without_actor_publisher():
    """Actor absent (nothing bound to the ZMQ endpoint) -> relay still emits gateway-only
    status; actor fields null. Non-blocking SUB never stalls."""
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import String

    ep = "tcp://127.0.0.1:%d" % free_port()  # nobody publishes here
    rclpy.init()
    relay_node = rclpy.create_node("hil_status_relay")
    RELAY.StatusRelay(relay_node, rate_hz=20.0, actor_status_zmq_endpoint=ep)
    src = rclpy.create_node("src")
    gw_pub = src.create_publisher(String, UC.TOPIC_GATEWAY_STATE, 10)
    sink = rclpy.create_node("sink")
    last = {}
    sink.create_subscription(
        String, UC.TOPIC_HIL_STATUS, lambda m: last.update(json.loads(m.data)), 10)

    ex = MultiThreadedExecutor()
    for n in (relay_node, src, sink):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    try:
        def _pub():
            g = String(); g.data = json.dumps({"gateway_state": "POLICY", "engaged": False})
            gw_pub.publish(g)

        got = _wait(lambda: (_pub(), last.get("gateway_state"))[1], 5.0)
        assert got == "POLICY"
        # actor fields present-but-null; UI shows "(no relay)".
        assert last.get("actor", {}).get("phase") is None
        assert UC.StatusModel(last).phase == UC.PH_IDLE
    finally:
        ex.shutdown()
        for n in (relay_node, src, sink):
            n.destroy_node()
        rclpy.shutdown()
        th.join(timeout=2.0)
