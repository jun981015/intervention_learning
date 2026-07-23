"""hil_gateway_node — the HIL gateway rclpy node (DESIGN §4.1, §3.3, §3.4, §3.8).

Thin rclpy WIRING layer around :class:`gateway_core.GatewayCore` (which holds all the
ROS-free logic: ZMQ server thread, arbiter FSM, policy-leader synthesis, safety clamps,
executed_action, freshness, mux state). This node only:

  * subscribes to the sensor + bridge topics and pushes them into the core;
  * publishes the core's mux outputs on the REAL topics every 30 Hz timer tick — it is the
    SOLE publisher of ``/gello/joint_states`` (joint MUX) and the gripper target topic
    (gripper MUX §3.8);
  * exposes the arbiter UI services (``~/take_over`` / ``~/return`` + episode events) and
    calls the gello bridge Trigger services on the core's behalf via async futures.

Threading (DESIGN §4.1b, MANDATORY):
  * ``MultiThreadedExecutor``; the 30 Hz publish timer in a MutuallyExclusiveCallbackGroup;
    subscriptions + services in a ReentrantCallbackGroup.
  * The ZMQ REP server + arbiter run on their OWN OS threads inside GatewayCore, OUTSIDE
    the executor; the REP handler never touches rclpy.

Runs on the ROBOT PC under the system ROS interpreter — imported via PYTHONPATH / colcon
overlay (realhil is NOT pip-installed there). **py3.10-compatible syntax only.**
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

# Make sibling gateway_core importable whether launched as a script or a module.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _default_config_path():
    return os.path.join(os.path.dirname(_HERE), "configs", "train_banana_ur7e.json")


class HilGatewayNode:
    """Constructed inside :func:`main` so the module imports without a ROS env."""

    def __init__(self, node, core, params):
        self.node = node
        self.core = core
        self.p = params
        self._cam_seq = {1: 0, 2: 0}

        import rclpy  # noqa: F401
        from rclpy.callback_groups import (MutuallyExclusiveCallbackGroup,
                                           ReentrantCallbackGroup)
        from sensor_msgs.msg import JointState, CompressedImage
        from std_msgs.msg import Float32, String
        from std_srvs.srv import Trigger

        self._JointState = JointState
        self._Float32 = Float32

        sub_grp = ReentrantCallbackGroup()
        timer_grp = MutuallyExclusiveCallbackGroup()

        # --- sole publishers of the REAL topics (joint + gripper MUX) ---
        self.pub_joints = node.create_publisher(JointState, params["joints_topic"], 10)
        self.pub_gripper = node.create_publisher(Float32, params["gripper_topic"], 10)

        # --- sensor + bridge subscriptions ---
        node.create_subscription(JointState, params["robot_joints_topic"],
                                 self._on_robot_joints, 10, callback_group=sub_grp)
        node.create_subscription(CompressedImage, params["cam1_topic"],
                                 lambda m: self._on_cam(1, m), 10, callback_group=sub_grp)
        node.create_subscription(CompressedImage, params["cam2_topic"],
                                 lambda m: self._on_cam(2, m), 10, callback_group=sub_grp)
        node.create_subscription(String, params["eef_state_topic"],
                                 self._on_eef_state, 10, callback_group=sub_grp)
        node.create_subscription(JointState, params["human_joints_topic"],
                                 self._on_human_joints, 10, callback_group=sub_grp)
        node.create_subscription(Float32, params["human_gripper_topic"],
                                 self._on_human_gripper, 10, callback_group=sub_grp)
        # MEASURED robotiq position -> state[6] (W4). Feeds the success AND-gate; must be
        # measured, not commanded. gello robotiq node publishes ~/position_percent.
        node.create_subscription(Float32, params["measured_gripper_topic"],
                                 self._on_measured_gripper, 10, callback_group=sub_grp)

        # --- arbiter UI services ---
        node.create_service(Trigger, "~/take_over", self._srv_take_over, callback_group=sub_grp)
        node.create_service(Trigger, "~/return", self._srv_return, callback_group=sub_grp)
        # software E-STOP (A): pause bridge + arbiter PAUSED (physical UR e-stop stays primary)
        node.create_service(Trigger, "~/estop", self._srv_estop, callback_group=sub_grp)
        for ev in ("success", "failure", "rerecord", "fp_veto"):
            node.create_service(Trigger, "~/%s" % ev,
                                self._make_event_srv(ev), callback_group=sub_grp)

        # --- gello bridge service clients (called by the core via bridge_call) ---
        self._bridge_clients = {}
        for name in ("pause", "resume", "eef_engage", "eef_disengage"):
            full = "%s/%s" % (params["bridge_ns"], name)
            self._bridge_clients[name] = node.create_client(
                Trigger, full, callback_group=sub_grp)

        # --- 30 Hz publish timer (own MutuallyExclusive group) ---
        self.timer = node.create_timer(1.0 / params["control_hz"], self._on_timer,
                                       callback_group=timer_grp)

        # --- status broadcast (5 Hz) ---
        self.pub_status = node.create_publisher(String, "~/state", 10)
        node.create_timer(0.2, self._on_status, callback_group=timer_grp)

    # -- bridge_call: async future, non-blocking for the timer/REP threads ---------- #
    def bridge_call(self, name, timeout_s=2.0):
        cli = self._bridge_clients.get(name)
        if cli is None:
            return False
        if not cli.service_is_ready():
            cli.wait_for_service(timeout_sec=timeout_s)
        if not cli.service_is_ready():
            self.node.get_logger().warn("bridge service %s unavailable" % name)
            return False
        from std_srvs.srv import Trigger
        fut = cli.call_async(Trigger.Request())
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout_s:
            time.sleep(0.002)  # MultiThreadedExecutor (other thread) completes the future
        if not fut.done():
            return False
        res = fut.result()
        return bool(res is not None and res.success)

    # -- sensor callbacks ---------------------------------------------------------- #
    @staticmethod
    def _capture_stamp(msg):
        """CAPTURE time from the message header (§4/W5), NOT receipt time — a camera
        republishing a stale frame at fresh receipt times must still trip the skew guard.
        Falls back to wall-clock only when the header stamp is unset (all-zero)."""
        try:
            st = msg.header.stamp
            secs = int(st.sec) + int(st.nanosec) * 1e-9
            if secs > 0.0:
                return secs
        except Exception:
            pass
        return time.time()

    def _on_robot_joints(self, msg):
        q = list(msg.position[:6])
        if len(q) == 6:
            self.core.set_robot_joints(q, self._capture_stamp(msg))

    def _on_cam(self, idx, msg):
        self._cam_seq[idx] += 1
        # cam1 seq is the master clock (§4); freshness skew uses the CAPTURE stamp (W5).
        self.core.set_camera(idx, bytes(msg.data), self._cam_seq[idx],
                             self._capture_stamp(msg))

    def _on_eef_state(self, msg):
        try:
            self.core.set_eef_state(json.loads(msg.data))
        except Exception:
            self.core.set_eef_state({"state": msg.data})

    def _on_human_joints(self, msg):
        q = list(msg.position[:6])
        if len(q) == 6:
            self.core.set_human_joints(q)

    def _on_human_gripper(self, msg):
        self.core.set_human_gripper(float(msg.data))

    def _on_measured_gripper(self, msg):
        self.core.set_gripper_position(float(msg.data))

    # -- 30 Hz publish timer ------------------------------------------------------- #
    def _on_timer(self):
        jt, gp = self.core.publish_tick()
        if jt is not None:
            m = self._JointState()
            m.header.stamp = self.node.get_clock().now().to_msg()
            m.name = list(self.p["ur_joint_names"])
            m.position = [float(v) for v in jt]
            self.pub_joints.publish(m)
        if gp is not None:
            g = self._Float32()
            g.data = float(gp)
            self.pub_gripper.publish(g)

    def _on_status(self):
        from std_msgs.msg import String
        s = String()
        # B: full status incl. bridge engage/reject telemetry (reject_reason, sigma_min,
        # joint_gap) so the UI shows live engage-gate feedback. Keeps the original
        # {gateway_state, mux_source, engaged} fields the M5 relay reads.
        s.data = json.dumps(self.core.status_payload())
        self.pub_status.publish(s)

    # -- arbiter services ---------------------------------------------------------- #
    def _srv_take_over(self, req, resp):
        self.core.request_take_over()
        resp.success = True
        resp.message = "take_over requested"
        return resp

    def _srv_return(self, req, resp):
        self.core.request_return()
        resp.success = True
        resp.message = "return requested"
        return resp

    def _srv_estop(self, req, resp):
        self.core.request_estop()
        resp.success = True
        resp.message = "ESTOP: bridge paused, arbiter PAUSED (physical e-stop stays primary)"
        return resp

    def _make_event_srv(self, ev):
        def _srv(req, resp):
            self.core.post_event(ev, True)
            resp.success = True
            resp.message = "event %s posted" % ev
            return resp
        return _srv


def _load_params(node):
    """Declare + read ROS params (fall back to CONTRACTS defaults)."""
    def _p(name, default):
        return node.declare_parameter(name, default).value

    ur_names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    return {
        "joints_topic": _p("joints_topic", "/gello/joint_states"),
        "gripper_topic": _p("gripper_topic",
                            "/gripper/gripper_client/target_gripper_width_percent"),
        "robot_joints_topic": _p("robot_joints_topic", "/joint_states"),
        "cam1_topic": _p("cam1_topic", "/cam1/color/image_raw/compressed"),
        "cam2_topic": _p("cam2_topic", "/cam2/color/image_raw/compressed"),
        "eef_state_topic": _p("eef_state_topic", "/gello_ur_bridge/eef/state"),
        "human_joints_topic": _p("human_joints_topic", "/gello/joint_states_human"),
        "human_gripper_topic": _p(
            "human_gripper_topic",
            "/gripper/gripper_client/target_gripper_width_percent_human"),
        # MEASURED robotiq position (W4). gello robotiq_gripper_modbus publishes
        # ~/position_percent; M6 confirms node name + that percent maps onto the offline
        # buffer's grip_pos scale.
        "measured_gripper_topic": _p("measured_gripper_topic",
                                     "/robotiq_gripper_modbus/position_percent"),
        "bridge_ns": _p("bridge_ns", "/gello_ur_bridge"),
        "control_hz": int(_p("control_hz", 30)),
        "zmq_endpoint": _p("zmq_endpoint", "tcp://127.0.0.1:5557"),
        "config_path": _p("config_path", _default_config_path()),
        "ur_joint_names": ur_names,
    }


def _make_core(params, bridge_call):
    """Build a GatewayCore from the realhil config (falls back to defaults)."""
    import gateway_core as GC
    kw = dict(zmq_endpoint=params["zmq_endpoint"], control_hz=params["control_hz"])
    try:
        from realhil.config import load_config
        cfg = load_config(params["config_path"])
        gw = cfg.gateway
        kw.update(
            step_size=cfg.step_size, rot_step_size=cfg.rot_step_size,
            v_max_policy=cfg.v_max_policy, control_hz=gw.control_hz,
            frame_wait_ms=gw.frame_wait_ms, freshness_skew_ms=gw.freshness_skew_ms,
            freshness_age_ms=gw.freshness_age_ms,
            max_deviation_rad=gw.robot.max_deviation_rad,
            resume_align_tol=gw.arbiter.resume_align_tol,
            engage_retry_hz=gw.arbiter.engage_retry_hz,
            zmq_endpoint=gw.zmq_endpoint,
        )
        if gw.robot.fixed_reset_joint_positions:
            kw["fixed_reset_joint_positions"] = gw.robot.fixed_reset_joint_positions
        if gw.robot.end_effector_bounds:
            kw["end_effector_bounds"] = gw.robot.end_effector_bounds
    except Exception as exc:  # pragma: no cover - config optional at bring-up
        print("[hil_gateway] config load failed (%r); using defaults" % exc)
    return GC.GatewayCore(bridge_call=bridge_call, **kw)


def main(args=None):
    """ROS 2 entry point."""
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init(args=args)
    node = rclpy.create_node("hil_gateway")
    params = _load_params(node)

    holder = {}

    def bridge_call(name):
        wiring = holder.get("wiring")
        return wiring.bridge_call(name) if wiring is not None else False

    core = _make_core(params, bridge_call)
    wiring = HilGatewayNode(node, core, params)
    holder["wiring"] = wiring

    core.start()  # ZMQ REP + arbiter threads
    node.get_logger().info("hil_gateway up: REP %s, joint MUX -> %s, gripper MUX -> %s"
                           % (core.zmq_endpoint, params["joints_topic"],
                              params["gripper_topic"]))

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        core.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
