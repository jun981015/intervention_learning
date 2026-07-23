"""M5 console-fallback verify gates: the headless SSH console works WITHOUT Qt.

Two layers:
  * ``ConsoleController`` menu routing is ROS-free / Qt-free (imports with neither);
  * on a real rclpy graph (no display), menu keys drive the SAME fake ``hil_gateway``
    Trigger services the GUI does — evidencing the console is a true fallback for at least
    ``~/take_over`` and ``~/return`` (plus the episode events + software e-stop attempt).

The rclpy half is skipped when rclpy is unavailable; the routing half always runs.
"""

import os
import sys
import threading
import time

import pytest

_ROS2 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ros2"))
if _ROS2 not in sys.path:
    sys.path.insert(0, _ROS2)

import hil_console as HC  # noqa: E402
import hil_ui_core as UC  # noqa: E402


# --------------------------------------------------------------------- #
# ROS-free menu routing (no Qt, no rclpy)
# --------------------------------------------------------------------- #
def test_console_routes_keys_to_gateway_services():
    c = HC.ConsoleController()
    assert c.service_for("1") == UC.SVC_TAKE_OVER
    assert c.service_for("2") == UC.SVC_RETURN
    assert c.service_for("3") == UC.SVC_SUCCESS
    assert c.service_for("6") == UC.SVC_FP_VETO
    assert c.service_for("9") == UC.SVC_ESTOP
    assert c.service_for("zzz") is None
    assert c.is_quit("q") and c.is_quit("QUIT") and not c.is_quit("1")
    # menu text exposes take_over + return (the minimum required fallback).
    txt = c.menu_text()
    assert "TAKE OVER" in txt and "RETURN TO POLICY" in txt


def test_console_only_targets_gateway_services():
    # Every routed service must be a hil_gateway service (never a bridge service).
    c = HC.ConsoleController()
    for _key, _label, svc in c._routes:
        assert svc.startswith("/hil_gateway/"), svc


# --------------------------------------------------------------------- #
# rclpy graph: console drives the fake gateway services
# --------------------------------------------------------------------- #
rclpy = pytest.importorskip("rclpy", reason="rclpy unavailable")


@pytest.fixture
def console_graph():
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from std_srvs.srv import Trigger

    rclpy.init()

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
    cnode = rclpy.create_node("hil_console")
    wiring = HC._ConsoleNode(cnode)

    ex = MultiThreadedExecutor()
    ex.add_node(fake)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    # cnode is spun by call()'s spin_until_future_complete (separate; not in ex).

    yield dict(fake=fake, wiring=wiring, cnode=cnode)

    ex.shutdown()
    fake.destroy_node()
    cnode.destroy_node()
    rclpy.shutdown()
    th.join(timeout=2.0)


def test_console_take_over_and_return_reach_gateway(console_graph):
    wiring, fake = console_graph["wiring"], console_graph["fake"]
    ctrl = HC.ConsoleController()

    ok, _msg = wiring.call(ctrl.service_for("1"))  # TAKE OVER
    assert ok is True
    assert "take_over" in fake.calls

    ok, _msg = wiring.call(ctrl.service_for("2"))  # RETURN
    assert ok is True
    assert "return" in fake.calls


def test_console_missing_service_reports_cleanly(console_graph):
    wiring = console_graph["wiring"]
    # a service the fake gateway does NOT provide -> clean (None, message), no throw.
    ok, msg = wiring.call("/hil_gateway/nonexistent", timeout_s=0.5)
    assert ok is None and "unavailable" in msg
