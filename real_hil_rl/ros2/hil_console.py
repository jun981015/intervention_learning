"""hil_console — headless SSH/console fallback for the M5 intervention UI (DESIGN §6).

A numbered-menu operator console extending the gello ``gello_operator_console_node`` pattern
into real_hil_rl (the submodule is reference-only, so this is a NEW file). Works over SSH
with NO Qt / no display — the required fallback when the PyQt5 UI can't run.

It drives the SAME ``hil_gateway`` std_srvs/Trigger services as the GUI (names centralized in
:mod:`hil_ui_core`), never a bridge service directly, and prints a one-line status header
built from the same :class:`hil_ui_core.StatusModel` as the GUI. Exposes at minimum
``~/take_over`` and ``~/return`` (menu 1/2), plus the episode events and the software-e-stop
attempt.

py3.10-compatible syntax. rclpy imported lazily so the module imports without a ROS env; the
menu-routing logic (:class:`ConsoleController`) is ROS-free and unit-tested.
"""

from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import hil_ui_core as UC  # noqa: E402


# ROS-free routing: menu key -> (human label, gateway service). Unit-testable.
MENU_ROUTES = [
    ("1", "TAKE OVER (policy -> human clutch)", UC.SVC_TAKE_OVER),
    ("2", "RETURN TO POLICY (hand back)", UC.SVC_RETURN),
    ("3", "SUCCESS (label episode)", UC.SVC_SUCCESS),
    ("4", "FAILURE (label episode)", UC.SVC_FAILURE),
    ("5", "RERECORD (discard + redo)", UC.SVC_RERECORD),
    ("6", "FP-VETO (during SUCCESS? hold -> reward 0)", UC.SVC_FP_VETO),
    ("9", "E-STOP software (gateway ~/estop; PHYSICAL e-stop is primary)", UC.SVC_ESTOP),
]


class ConsoleController:
    """ROS-free menu router: maps a keypress to a gateway service (or None)."""

    def __init__(self, routes=None):
        self._routes = list(routes if routes is not None else MENU_ROUTES)
        self._by_key = {k: (lbl, svc) for k, lbl, svc in self._routes}

    def menu_text(self):
        lines = ["", "===== HIL-SERL Intervention Console ====="]
        for key, label, _svc in self._routes:
            lines.append("  %2s) %s" % (key, label))
        lines.append("   q) quit (does NOT stop the robot — use Ctrl-C / PHYSICAL e-stop)")
        lines.append("=========================================")
        lines.append("select > ")
        return "\n".join(lines)

    def service_for(self, key):
        key = (key or "").strip().lower()
        if key in self._by_key:
            return self._by_key[key][1]
        return None

    def is_quit(self, key):
        return (key or "").strip().lower() in ("q", "quit", "exit")


class _ConsoleNode:
    """rclpy wiring: status header subscriptions + Trigger clients."""

    def __init__(self, node):
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        self._node = node
        self._Trigger = Trigger
        self._relay = None
        self._gw = None
        node.create_subscription(String, UC.TOPIC_HIL_STATUS, self._on_relay, 10)
        node.create_subscription(String, UC.TOPIC_GATEWAY_STATE, self._on_gw, 10)
        self._clients = {}

    def _on_relay(self, msg):
        try:
            self._relay = json.loads(msg.data)
        except Exception:  # noqa: BLE001
            pass

    def _on_gw(self, msg):
        try:
            self._gw = json.loads(msg.data)
        except Exception:  # noqa: BLE001
            pass

    def status_header(self):
        relay = dict(self._relay) if self._relay else None
        if relay is None:
            merged = UC.merge_status(gateway=self._gw)
        else:
            if self._gw:
                for k in ("gateway_state", "mux_source", "engaged"):
                    if k in self._gw:
                        relay[k] = self._gw[k]
            merged = relay
        sm = UC.StatusModel(merged)
        return " | ".join([sm.gateway_line(), sm.bridge_line(), sm.episode_line()])

    def _client(self, svc):
        cli = self._clients.get(svc)
        if cli is None:
            cli = self._node.create_client(self._Trigger, svc)
            self._clients[svc] = cli
        return cli

    def call(self, svc, timeout_s=5.0):
        import rclpy
        cli = self._client(svc)
        if not cli.wait_for_service(timeout_sec=timeout_s):
            return None, "service %s unavailable (is the gateway up?)" % svc
        fut = cli.call_async(self._Trigger.Request())
        rclpy.spin_until_future_complete(self._node, fut, timeout_sec=timeout_s)
        resp = fut.result()
        if resp is None:
            return None, "no response (timeout)"
        return bool(resp.success), (resp.message or "")


def _pump(node, timeout_sec=0.2):
    import rclpy
    end = node.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
    while node.get_clock().now().nanoseconds < end:
        rclpy.spin_once(node, timeout_sec=0.05)


def main(args=None):
    import rclpy
    rclpy.init(args=args)
    node = rclpy.create_node("hil_console")
    wiring = _ConsoleNode(node)
    ctrl = ConsoleController()
    print("HIL-SERL console — drives the hil_gateway arbiter services over SSH (no Qt).")
    try:
        while rclpy.ok():
            _pump(node, 0.2)
            print(wiring.status_header())
            try:
                choice = input(ctrl.menu_text()).strip().lower()
            except EOFError:
                break
            if ctrl.is_quit(choice):
                print("console closed (robot NOT stopped — Ctrl-C / physical e-stop).")
                break
            svc = ctrl.service_for(choice)
            if svc is None:
                print("[!] unknown choice %r" % choice)
                continue
            ok, msg = wiring.call(svc)
            mark = "OK" if ok else "ERR"
            print("[%s] %s -> %s" % (mark, svc, msg))
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
