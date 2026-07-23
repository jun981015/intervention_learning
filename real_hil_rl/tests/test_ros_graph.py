"""M4 ROS-graph integration — gateway node + mock bridge on a REAL rclpy graph (no robot).

Evidences the gates that need the actual ROS wiring (topic names, remaps, service plumbing,
MultiThreadedExecutor threading), complementing the ROS-free logic gates in
``test_gateway_core.py``:

  * gate 3 — mux exclusivity on the REAL ``/gello/joint_states`` topic: in POLICY the
    gateway publishes its policy source; after TAKE OVER (bridge ENGAGED) the SAME topic
    carries the human source and nothing else;
  * gate 4 — full arbiter cycle over the ROS services (``/hil_gateway/take_over`` /
    ``/hil_gateway/return``) with the mock bridge's ``/gello_ur_bridge/eef/state`` as the
    ``intervening`` ground truth.

Everything runs in ONE process: MockBridge + gateway wiring + a sensor stub under a
MultiThreadedExecutor on a background thread; a ZMQ client drives the gateway. Skipped
when rclpy is unavailable.
"""

import os
import sys
import threading
import time

import numpy as np
import pytest

# msgpack (scratch --target) + ros2 dir + ur_kin.
_SCRATCH = ("/tmp/claude-1002/-home-theo-lab-intervention-learning/"
            "9a165295-fd6f-4088-9459-6ed371d207cd/scratchpad/pydeps")
for _d in (_SCRATCH,):
    if _d not in sys.path:
        sys.path.append(_d)
_ROS2 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ros2"))
if _ROS2 not in sys.path:
    sys.path.insert(0, _ROS2)
_UK = os.environ.get("UR_GELLO_BRINGUP_SRC",
                     "/home/theo_lab/gello_software/ros2_ur_ws/src/ur_gello_bringup")
if os.path.isdir(_UK) and _UK not in sys.path:
    sys.path.insert(0, _UK)

rclpy = pytest.importorskip("rclpy", reason="rclpy unavailable")
pytest.importorskip("msgpack", reason="msgpack unavailable")

from realhil.env.gateway_client import GatewayClient  # noqa: E402
from realhil.kinematics import fk  # noqa: E402

_Q_HOME = np.array([0.0, -1.2, 1.2, -1.5, 1.57, 0.0])
_EP_PORT = [5799]


def _fresh_ep():
    _EP_PORT[0] += 1
    return "tcp://127.0.0.1:%d" % _EP_PORT[0]


def _cv2_jpeg():
    import cv2
    arr = np.full((16, 16, 3), 60, np.uint8)
    ok, enc = cv2.imencode(".jpg", arr)
    return enc.tobytes()


@pytest.fixture
def graph():
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import JointState, CompressedImage
    import mock_bridge_node  # noqa: F401
    import hil_gateway_node as HG
    import gateway_core as GC

    rclpy.init()

    # --- mock bridge (services under /gello_ur_bridge, eef/state publisher) ---
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    class MockBridge(Node):
        def __init__(self):
            super().__init__("gello_ur_bridge")
            self._state = "DISENGAGED"
            self._paused = True
            self.create_service(Trigger, "~/pause", self._pause)
            self.create_service(Trigger, "~/resume", self._resume)
            self.create_service(Trigger, "~/eef_engage", self._engage)
            self.create_service(Trigger, "~/eef_disengage", self._disengage)
            self._sp = self.create_publisher(String, "~/eef/state", 10)
            self.reject_reason = None      # simulated engage-gate feedback (B)
            self.create_timer(0.02, self._pub)

        def _pause(self, q, r): self._paused = True; r.success = True; r.message = "p"; return r
        def _resume(self, q, r): self._paused = False; r.success = True; r.message = "r"; return r
        def _engage(self, q, r):
            self._state = "ENGAGED"; r.success = True; r.message = "e"; return r
        def _disengage(self, q, r):
            self._state = "DISENGAGED"; r.success = True; r.message = "d"; return r
        def _pub(self):
            import json
            m = String()
            m.data = json.dumps({"state": self._state, "reject_reason": self.reject_reason,
                                 "sigma_min": 0.12})
            self._sp.publish(m)

    bridge = MockBridge()

    # --- gateway wiring around a real core ---
    gnode = rclpy.create_node("hil_gateway")
    params = HG._load_params(gnode)
    ep = _fresh_ep()  # unique ZMQ endpoint per test so sequential tests never collide
    params["zmq_endpoint"] = ep

    holder = {}
    core = GC.GatewayCore(bridge_call=lambda n: holder["w"].bridge_call(n),
                          zmq_endpoint=ep, engage_retry_hz=20.0,
                          freshness_age_ms=500.0)
    wiring = HG.HilGatewayNode(gnode, core, params)
    holder["w"] = wiring
    core.start()

    # --- sensor stub: /joint_states + cam1/cam2 at 30 Hz ---
    stub = rclpy.create_node("sensor_stub")
    js_pub = stub.create_publisher(JointState, "/joint_states", 10)
    c1 = stub.create_publisher(CompressedImage, "/cam1/color/image_raw/compressed", 10)
    c2 = stub.create_publisher(CompressedImage, "/cam2/color/image_raw/compressed", 10)
    human_pub = stub.create_publisher(JointState, "/gello/joint_states_human", 10)
    jpeg = _cv2_jpeg()
    stateobj = {"q": _Q_HOME.copy(), "human": _Q_HOME + 0.05}

    def _tick():
        js = JointState(); js.name = list(params["ur_joint_names"])
        js.position = [float(v) for v in stateobj["q"]]
        js_pub.publish(js)
        for pub in (c1, c2):
            im = CompressedImage(); im.format = "jpeg"; im.data = jpeg
            pub.publish(im)
        hm = JointState(); hm.position = [float(v) for v in stateobj["human"]]
        human_pub.publish(hm)
    stub.create_timer(1.0 / 30.0, _tick)

    # --- capture nodes: REAL /gello/joint_states (mux output) + /hil_gateway/state (B) ---
    cap = rclpy.create_node("cap")
    captured = []
    cap.create_subscription(JointState, "/gello/joint_states",
                            lambda m: captured.append(np.array(m.position[:6])), 10)
    status = []
    from std_msgs.msg import String as _String
    cap.create_subscription(_String, "/hil_gateway/state",
                            lambda m: status.append(m.data), 10)

    ex = MultiThreadedExecutor()
    for n in (bridge, gnode, stub, cap):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    yield dict(core=core, bridge=bridge, captured=captured, stateobj=stateobj,
               gnode=gnode, params=params, status=status, ep=ep)

    # teardown order matters: stop the spin thread BEFORE destroying nodes, else the
    # executor races the destroy ("Destroyable ... destruction was requested").
    ex.shutdown()
    th.join(timeout=3.0)
    core.stop()
    for n in (bridge, gnode, stub, cap):
        try:
            n.destroy_node()
        except Exception:
            pass
    rclpy.shutdown()


def _wait(pred, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _call_trigger(node, srv_name, timeout=5.0):
    from std_srvs.srv import Trigger
    cli = node.create_client(Trigger, srv_name)
    assert cli.wait_for_service(timeout_sec=timeout), srv_name
    fut = cli.call_async(Trigger.Request())
    t0 = time.time()
    while not fut.done() and time.time() - t0 < timeout:
        time.sleep(0.02)
    assert fut.done(), srv_name
    return fut.result()


def test_ros_graph_arbiter_cycle_and_mux(graph):
    core = graph["core"]
    captured = graph["captured"]
    stateobj = graph["stateobj"]
    gnode = graph["gnode"]

    # let sensors flow
    assert _wait(lambda: core._robot_joints is not None, 5.0), "no /joint_states reached core"
    assert _wait(lambda: core._obs_snapshot is not None
                 and "state" in core._obs_snapshot, 5.0), "no obs snapshot"

    # --- drive POLICY over ZMQ so the drive integrator seeds + publishes ---
    client = GatewayClient(endpoint=graph["ep"], recv_timeout_ms=3000)
    try:
        client.reset()
        for i in range(20):
            client.step(np.array([0.5, 0, 0, 0, 0, 0, 1], np.float32), i)
            time.sleep(0.01)
    finally:
        client.close()
    assert _wait(lambda: len(captured) > 0, 5.0), "gateway never published /gello/joint_states"
    n_policy = len(captured)
    # policy source tracks the drive integrator (near home), NOT the human value.
    last_policy = captured[-1]
    assert np.max(np.abs(last_policy - stateobj["human"])) > 0.02, "mux leaked human source in POLICY"

    # --- TAKE OVER --- (wait on the ACTUAL engaged ground truth, not a bare sleep)
    _call_trigger(gnode, "/hil_gateway/take_over")
    assert _wait(lambda: core.state == "HUMAN" and core._is_engaged(), 5.0), \
        "arbiter did not reach HUMAN/ENGAGED"

    # Mux exclusivity in steady state: wait until the tail of the REAL topic is all-human
    # (any pre-switch POLICY message still in flight drains; then only the human source
    # flows). Synchronizes on published content, not on a fixed delay.
    human = stateobj["human"]
    captured.clear()
    assert _wait(lambda: len(captured) >= 5
                 and all(np.max(np.abs(m - human)) < 1e-6 for m in captured[-5:]), 5.0), \
        "mux did not converge to the human source in HUMAN"

    # --- RETURN --- (wait until DISENGAGED actually propagates to the gateway)
    live = _Q_HOME + 0.02
    stateobj["q"] = live  # robot actual moved during intervention
    # Synchronize: the handback reseeds the drive from core._robot_joints, so wait until
    # the new live pose has actually propagated to the core BEFORE triggering RETURN
    # (else the reseed captures the pre-move pose and the snap-back check races).
    assert _wait(lambda: core._robot_joints is not None
                 and np.max(np.abs(core._robot_joints - live)) < 1e-6, 3.0), \
        "live pose did not propagate to core before RETURN"
    _call_trigger(gnode, "/hil_gateway/return")
    assert _wait(lambda: core.state == "POLICY" and not core._is_engaged(), 5.0), \
        "arbiter did not return to POLICY/DISENGAGED"
    # no snap-back: reseeded to live pose -> the policy mux tail sits at the live joints.
    captured.clear()
    assert _wait(lambda: len(captured) >= 3
                 and all(np.max(np.abs(m - live)) < 5e-3 for m in captured[-3:]), 4.0), \
        "snap-back on handback (policy mux not at live pose)"


import json  # noqa: E402


def test_ros_graph_estop_and_status_reject_reason(graph):
    core = graph["core"]
    bridge = graph["bridge"]
    status = graph["status"]
    gnode = graph["gnode"]
    captured = graph["captured"]

    assert _wait(lambda: core._robot_joints is not None, 5.0)

    # --- B: the bridge engage/reject reason propagates to /hil_gateway/state ---
    bridge.reject_reason = "hold GELLO still…"
    assert _wait(lambda: any('"reject_reason": "hold GELLO still' in s for s in status), 5.0), \
        "reject_reason did not reach /hil_gateway/state"
    latest = json.loads(status[-1])
    # original fields preserved for the M5 relay + new telemetry present
    for k in ("gateway_state", "mux_source", "engaged", "eef_state", "reject_reason", "sigma_min"):
        assert k in latest, "missing %s in ~/state" % k
    bridge.reject_reason = None

    # --- A: software E-STOP pauses the bridge + arbiter, mux stops publishing ---
    # seed the drive so POLICY would otherwise be publishing.
    client = GatewayClient(endpoint=graph["ep"], recv_timeout_ms=3000)
    try:
        client.reset()
        for i in range(10):
            client.step(np.array([0.4, 0, 0, 0, 0, 0, 1], np.float32), i)
            time.sleep(0.01)
    finally:
        client.close()
    assert _wait(lambda: core.state == "POLICY", 3.0)

    _call_trigger(gnode, "/hil_gateway/estop")
    # arbiter PAUSED immediately + the bridge ~/pause was invoked (mock._paused True).
    assert _wait(lambda: core.state == "PAUSED", 3.0), "estop did not pause the arbiter"
    assert _wait(lambda: bridge._paused is True, 3.0), "estop did not call the bridge ~/pause"
    # PAUSED -> the mux publishes nothing new (no dual-writer / runaway).
    captured.clear()
    settled = _wait(lambda: len(captured) >= 3, 0.3)  # give the 30 Hz timer a window
    assert not settled and len(captured) == 0, "mux still published after estop"
