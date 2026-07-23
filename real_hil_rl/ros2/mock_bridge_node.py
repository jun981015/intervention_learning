"""mock_bridge_node — fake gello bridge for robot-free ROS-graph tests (DESIGN §8 M4).

Exposes the exact service/state surface the gateway arbiter talks to, so the full
POLICY -> TAKE OVER -> HUMAN -> RETURN cycle + mux exclusivity can be exercised against a
REAL ROS graph with NO robot and NO gello submodule build:

  * services (std_srvs/Trigger): ``~/pause``, ``~/resume``, ``~/eef_engage``,
    ``~/eef_disengage`` (defaults: /gello_ur_bridge/*, matching the gateway's bridge_ns);
  * ``~/eef/state`` (std_msgs/String JSON, 20 Hz) with the {BOOTSTRAP, ENGAGED,
    DISENGAGED} state field the gateway uses as the ``intervening`` ground truth (§5);
  * echoes the currently-commanded ``/gello/joint_states`` (the gateway's mux output) to
    ``~/commanded`` whenever NOT paused — the "what reached the robot" signal a test bags
    to check zero-jump + mux exclusivity.

The preferred M4 alternative is the real ``gello_ur_bridge`` on
``ur7e_gello_eef_mock.launch.py`` + ``fake_gello``; this node is the lighter, build-free
fallback that keeps the graph tests hermetic. py3.10-compatible syntax.
"""

from __future__ import annotations

import json


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from sensor_msgs.msg import JointState

    class MockBridge(Node):
        def __init__(self):
            super().__init__("gello_ur_bridge")  # name -> services live under this ns
            self.declare_parameter("start_state", "DISENGAGED")
            self.declare_parameter("engage_ok", True)
            self.declare_parameter("resume_ok", True)
            self.declare_parameter("leader_topic", "/gello/joint_states")

            self._state = str(self.get_parameter("start_state").value)
            self._paused = True
            self._last_leader = None

            self.create_service(Trigger, "~/pause", self._on_pause)
            self.create_service(Trigger, "~/resume", self._on_resume)
            self.create_service(Trigger, "~/eef_engage", self._on_engage)
            self.create_service(Trigger, "~/eef_disengage", self._on_disengage)

            self._state_pub = self.create_publisher(String, "~/eef/state", 10)
            self._cmd_pub = self.create_publisher(JointState, "~/commanded", 10)
            self.create_subscription(
                JointState, self.get_parameter("leader_topic").value,
                self._on_leader, 10)
            self.create_timer(0.05, self._pub_state)
            self.get_logger().info("mock gello bridge up (services under /gello_ur_bridge)")

        def _on_pause(self, req, resp):
            self._paused = True
            resp.success = True
            resp.message = "paused"
            return resp

        def _on_resume(self, req, resp):
            ok = bool(self.get_parameter("resume_ok").value)
            self._paused = not ok
            resp.success = ok
            resp.message = "resumed" if ok else "resume refused"
            return resp

        def _on_engage(self, req, resp):
            ok = bool(self.get_parameter("engage_ok").value)
            if ok:
                self._state = "ENGAGED"
                self._paused = False
            resp.success = ok
            resp.message = "ENGAGED" if ok else "engage refused"
            return resp

        def _on_disengage(self, req, resp):
            self._state = "DISENGAGED"
            self._paused = True
            resp.success = True
            resp.message = "DISENGAGED (robot holds)"
            return resp

        def _on_leader(self, msg):
            self._last_leader = msg
            # Only forward to the robot when NOT paused (the real bridge holds when paused).
            if not self._paused:
                self._cmd_pub.publish(msg)

        def _pub_state(self):
            s = String()
            s.data = json.dumps({"mode": "eef", "state": self._state,
                                 "paused": self._paused})
            self._state_pub.publish(s)

    rclpy.init(args=args)
    node = MockBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
