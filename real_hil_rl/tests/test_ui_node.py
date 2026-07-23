"""M5 UI-node verify gates on a REAL rclpy graph (no robot, no display).

Runs the PyQt5 UI (``QT_QPA_PLATFORM=offscreen``) against a fake ``hil_gateway`` node whose
7 Trigger services record every call, plus stub status publishers, all on one
MultiThreadedExecutor. Evidences the DESIGN §8 M5 gates that need the ROS wiring:

  * button-driven full TAKE OVER -> RETURN cycle issues the correct gateway service calls;
  * the live engage/reject reason renders from the status the UI subscribes to;
  * the §5 FP-veto 3 s countdown works end-to-end (arm -> ~/fp_veto call; lapse -> closed);
  * structural gating: NEEDS_LABEL blocks TAKE OVER until a label is submitted;
  * the UI constructs headless with no display.

Skipped when rclpy or PyQt5 are unavailable.
"""

import json
import os
import sys
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROS2 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ros2"))
if _ROS2 not in sys.path:
    sys.path.insert(0, _ROS2)

rclpy = pytest.importorskip("rclpy", reason="rclpy unavailable")
pytest.importorskip("PyQt5", reason="PyQt5 unavailable")

import hil_ui_core as UC  # noqa: E402
import hil_ui_node as UN  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(["test"])
    yield app


@pytest.fixture
def ui_graph(qapp):
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    rclpy.init()

    # --- fake gateway: 7 Trigger services that record every call ---
    class FakeGateway(Node):
        def __init__(self):
            super().__init__("hil_gateway")
            self.calls = []
            for ev in ("take_over", "return", "success", "failure", "rerecord",
                       "fp_veto", "estop"):
                self.create_service(Trigger, "~/%s" % ev, self._make(ev))

        def _make(self, ev):
            def _srv(req, resp):
                self.calls.append(ev)
                resp.success = True
                resp.message = "%s ok" % ev
                return resp
            return _srv

    fake = FakeGateway()

    # --- status publishers (gateway ~/state + relay /hil_status) ---
    stub = rclpy.create_node("status_stub")
    gw_pub = stub.create_publisher(String, UC.TOPIC_GATEWAY_STATE, 10)
    relay_pub = stub.create_publisher(String, UC.TOPIC_HIL_STATUS, 10)

    def pub_gw(d):
        m = String(); m.data = json.dumps(d); gw_pub.publish(m)

    def pub_relay(d):
        m = String(); m.data = json.dumps(d); relay_pub.publish(m)

    # --- UI node + window ---
    uinode = rclpy.create_node("hil_ui")
    ros = UN.HilUiRosNode(uinode)
    win = UN.HilUiWindow(ros)
    win._timer.stop()  # drive _refresh() manually from the test thread

    ex = MultiThreadedExecutor()
    for n in (fake, stub, uinode):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    yield dict(fake=fake, win=win, ros=ros, pub_gw=pub_gw, pub_relay=pub_relay)

    ex.shutdown()
    for n in (fake, stub, uinode):
        n.destroy_node()
    rclpy.shutdown()
    th.join(timeout=2.0)


def _wait(pred, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _pump_refresh(win, n=6, dt=0.05):
    """Tick the Qt refresh + let the executor breathe (services ready, futures complete)."""
    for _ in range(n):
        win._refresh()
        time.sleep(dt)


def test_ui_constructs_offscreen(ui_graph):
    win = ui_graph["win"]
    # builds without a display; core widgets present.
    assert win._btn_take is not None and win._btn_veto is not None
    win._refresh()  # one tick must not throw with empty status
    assert "gateway" in win._lbl_gateway.text()


def test_take_over_return_cycle_calls_services(ui_graph):
    win, fake, pub_gw = ui_graph["win"], ui_graph["fake"], ui_graph["pub_gw"]
    ros = ui_graph["ros"]

    assert _wait(lambda: ros.ready(UC.SVC_TAKE_OVER), 5.0), "take_over service never ready"

    # POLICY -> TAKE OVER enabled; click it.
    pub_gw({"gateway_state": "POLICY", "mux_source": "POLICY", "engaged": False})
    assert _wait(lambda: win._ros.latest_merged().get("gateway_state") == "POLICY", 3.0)
    _pump_refresh(win)
    assert win._m_take._gate, "TAKE OVER not gated-enabled in POLICY"
    win._m_take._on_clicked()
    assert _wait(lambda: "take_over" in fake.calls, 5.0), "take_over service not called"

    # HUMAN -> RETURN enabled; click it.
    pub_gw({"gateway_state": "HUMAN", "mux_source": "HUMAN", "engaged": True})
    assert _wait(lambda: win._ros.latest_merged().get("gateway_state") == "HUMAN", 3.0)
    _pump_refresh(win)
    assert win._m_return._gate, "RETURN not gated-enabled in HUMAN"
    win._m_return._on_clicked()
    assert _wait(lambda: "return" in fake.calls, 5.0), "return service not called"


def test_reject_reason_renders_live(ui_graph):
    win, pub_relay = ui_graph["win"], ui_graph["pub_relay"]
    merged = UC.merge_status(
        gateway={"gateway_state": "HANDOVER", "mux_source": "HUMAN", "engaged": False},
        eef={"state": "DISENGAGED", "reject_reason": "hold GELLO still (leader moving)"})
    pub_relay(merged)
    assert _wait(
        lambda: (win._refresh() or True) and
        "hold GELLO still" in win._lbl_bridge.text(), 4.0), win._lbl_bridge.text()


def test_fp_veto_countdown_end_to_end(ui_graph):
    win, fake, pub_relay = ui_graph["win"], ui_graph["fake"], ui_graph["pub_relay"]
    ros = ui_graph["ros"]
    assert _wait(lambda: ros.ready(UC.SVC_FP_VETO), 5.0)

    # PENDING_SUCCESS with a 3 s window from now -> veto armed + countdown shown.
    now = time.time()
    pub_relay(UC.merge_status(
        gateway={"gateway_state": "PAUSED"},
        actor={"episode": 5, "phase": UC.PH_PENDING_SUCCESS,
               "pending_success_deadline": now + 3.0}))
    assert _wait(lambda: win._ros.latest_merged().get("actor", {}).get("phase")
                 == UC.PH_PENDING_SUCCESS, 3.0)
    _pump_refresh(win, n=3)
    assert win._m_veto._gate, "FP-VETO not armed during PENDING_SUCCESS"
    assert "FP-VETO" in win._btn_veto.text()
    # click -> ~/fp_veto called (relays the veto; no buffer edit here).
    win._m_veto._on_clicked()
    assert _wait(lambda: "fp_veto" in fake.calls, 5.0), "fp_veto service not called"

    # window lapses (deadline in the past) -> veto disabled, "window closed".
    pub_relay(UC.merge_status(
        actor={"episode": 6, "phase": UC.PH_PENDING_SUCCESS,
               "pending_success_deadline": time.time() - 1.0}))
    assert _wait(lambda: win._ros.latest_merged().get("actor", {}).get("episode") == 6, 3.0)
    _pump_refresh(win, n=3)
    assert not win._m_veto._gate
    assert "closed" in win._btn_veto.text().lower()


def test_needs_label_blocks_take_over(ui_graph):
    win, pub_relay = ui_graph["win"], ui_graph["pub_relay"]
    pub_relay(UC.merge_status(
        gateway={"gateway_state": "POLICY"},
        actor={"episode": 8, "phase": UC.PH_NEEDS_LABEL}))
    assert _wait(lambda: win._ros.latest_merged().get("actor", {}).get("phase")
                 == UC.PH_NEEDS_LABEL, 3.0)
    _pump_refresh(win, n=3)
    # structural gate: TAKE OVER blocked, FAILURE required.
    assert not win._m_take._gate, "TAKE OVER should be blocked while unlabeled"
    assert win._m_failure._gate, "FAILURE should be enabled while NEEDS_LABEL"
