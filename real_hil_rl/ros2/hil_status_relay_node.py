"""hil_status_relay_node — the M5 status-relay (DESIGN §6 status relay; §5).

Folds the status sources the UI needs into ONE ``/hil_status`` topic (``std_msgs/String``
JSON, 5 Hz) via the ROS-free :func:`hil_ui_core.merge_status` contract, so the PyQt5 UI (and
the console) subscribe to a single, stable topic and never touch a bridge service:

  * ``/hil_gateway/state``        (M4 gateway, ROS)  -> gateway_state, mux_source, engaged
  * ``/gello_ur_bridge/eef/state``(gello bridge, ROS) -> live engage/reject reason
      ("hold GELLO still…"), sigma_min, gamma, joint_gap. This CLOSES the gap that M4's
      ``~/state`` does not republish the eef reject reason: the relay (a node WE own) reads
      the bridge's telemetry TOPIC — it never calls a bridge service.
  * actor stats over **ZMQ PUB** (M3). The actor is a py3.12 NON-ROS process — it speaks ZMQ,
      not rclpy — so it PUBLISHES its per-step stats on a ZMQ PUB status socket that this
      relay SUBs (msgpack, the frozen CONTRACTS §3 wire codec), NOT a ROS topic. The SUB is
      drained NON-BLOCKING each timer tick so it never stalls the ROS spin; the actor being
      absent/late is fine (relay runs on gateway-only status, actor fields null until the
      PUB connects).

STATUS-RELAY CONTRACT — what M3's actor must PUBLISH on the ZMQ status socket
(``ACTOR_STATUS_ZMQ_ENDPOINT`` = ``tcp://127.0.0.1:5558`` by default; msgpack ``pack`` from
``realhil.env.gateway_client``, ~5-10 Hz), one msgpack map per message:
      {"episode": int, "step": int,
       "phase": "RUNNING|PENDING_SUCCESS|NEEDS_LABEL|RESET|FAULT",
       "reward_prob": float(0..1), "grip_pos": float, "actor_hz": float,
       "pending_success_deadline": float|null,   # epoch secs; set while PENDING_SUCCESS
       "learner": {"online_buf": int, "offline_buf": int,
                   "update_count": int, "last_push_t": float}}
This schema is AUTHORITATIVE (field names are fixed); ``phase`` drives the UI's structural
labeling gate + the §5 veto countdown, and ``pending_success_deadline`` drives the countdown
value. The actor already holds all of it (classifier P, TimeLimit step, the pending-success
hold, the gRPC learner stats it receives); the only new piece is the small PUB emit.

py3.10-compatible syntax; rclpy + zmq + the msgpack codec are imported lazily so the module
imports without a ROS env / without the extras.
"""

from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import hil_ui_core as UC  # noqa: E402


class StatusRelay:
    """rclpy wiring around the ROS-free merge. Keeps last-of-each source; republishes the
    merged ``/hil_status`` on a timer. Actor stats come over a NON-BLOCKING ZMQ SUB drained
    each tick (bounded); the two ROS sources over subscriptions."""

    def __init__(self, node, rate_hz=5.0,
                 actor_status_zmq_endpoint=UC.ACTOR_STATUS_ZMQ_ENDPOINT,
                 actor_drain_max=64):
        from std_msgs.msg import String
        self._String = String
        self._node = node
        self._gw = None
        self._eef = None
        self._actor = None
        self._actor_drain_max = int(actor_drain_max)

        node.create_subscription(String, UC.TOPIC_GATEWAY_STATE, self._on_gw, 10)
        node.create_subscription(String, UC.TOPIC_BRIDGE_EEF_STATE, self._on_eef, 10)
        self._pub = node.create_publisher(String, UC.TOPIC_HIL_STATUS, 10)

        # --- actor ZMQ PUB SUB (msgpack). Connect is non-fatal if zmq/codec absent. ---
        self._zmq_ep = actor_status_zmq_endpoint
        self._sub = None
        self._unpack = None
        self._zmq = None
        self._connect_actor_sub()

        node.create_timer(1.0 / max(rate_hz, 1.0), self._tick)

    # -- ROS sources ------------------------------------------------------ #
    @staticmethod
    def _parse(msg):
        try:
            return json.loads(msg.data)
        except Exception:  # noqa: BLE001 - a malformed payload must never crash the relay
            return None

    def _on_gw(self, msg):
        j = self._parse(msg)
        if j is not None:
            self._gw = j

    def _on_eef(self, msg):
        j = self._parse(msg)
        if j is not None:
            self._eef = j

    # -- actor ZMQ SUB (non-blocking) ------------------------------------- #
    def _connect_actor_sub(self):
        """Open a SUB to the actor's status PUB. Absent actor/codec is graceful: the relay
        runs on gateway-only status and retries the connect on the next tick."""
        if self._zmq_ep is None:
            return
        try:
            import zmq
            from realhil.env.gateway_client import unpack
        except Exception as exc:  # noqa: BLE001 - zmq/msgpack not installed here
            self._log("actor status SUB unavailable (%r); gateway-only status" % exc)
            self._sub = None
            return
        try:
            self._zmq = zmq
            ctx = zmq.Context.instance()
            s = ctx.socket(zmq.SUB)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.SUBSCRIBE, b"")
            s.connect(self._zmq_ep)  # SUB connect succeeds even with no publisher yet
            self._sub = s
            self._unpack = unpack
            self._log("actor status SUB connected: %s" % self._zmq_ep)
        except Exception as exc:  # noqa: BLE001
            self._log("actor status SUB connect failed (%r)" % exc)
            self._sub = None

    def _drain_actor(self):
        """Non-blocking, bounded drain: keep only the LATEST actor stats message."""
        if self._sub is None:
            self._connect_actor_sub()
            if self._sub is None:
                return
        latest = None
        for _ in range(self._actor_drain_max):
            try:
                latest = self._sub.recv(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
            except Exception:  # noqa: BLE001 - never stall / crash the ROS spin on SUB error
                break
        if latest is not None:
            try:
                self._actor = self._unpack(latest)
            except Exception:  # noqa: BLE001 - malformed actor payload -> keep last good
                pass

    # -- merge + publish -------------------------------------------------- #
    def merged(self):
        return UC.merge_status(gateway=self._gw, eef=self._eef, actor=self._actor)

    def _tick(self):
        self._drain_actor()
        m = self._String()
        m.data = json.dumps(self.merged())
        self._pub.publish(m)

    def _log(self, text):
        try:
            self._node.get_logger().info(text)
        except Exception:  # noqa: BLE001
            pass


def main(args=None):
    import rclpy
    rclpy.init(args=args)
    node = rclpy.create_node("hil_status_relay")
    ep = node.declare_parameter(
        "actor_status_zmq_endpoint", UC.ACTOR_STATUS_ZMQ_ENDPOINT).value
    StatusRelay(node, actor_status_zmq_endpoint=ep)
    node.get_logger().info(
        "hil_status_relay up: %s + %s + actor-ZMQ(%s) -> %s" % (
            UC.TOPIC_GATEWAY_STATE, UC.TOPIC_BRIDGE_EEF_STATE, ep, UC.TOPIC_HIL_STATUS))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
