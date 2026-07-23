"""session_recorder — full-res rosbag2 session recorder (DESIGN §4.8). py3.10 syntax.

The RL replay buffer keeps only lossy 128x128 crops; that is useless for classifier
hardening (M6.7) and FP forensics. This node records, in parallel with every session, the
full-resolution + raw streams to a per-session rosbag2:

  * full-res compressed cam1/cam2, robot ``/joint_states``, the gateway's mux output
    ``/gello/joint_states``, the human source ``/gello/joint_states_human``, both gripper
    target topics, the bridge ``~/eef/state``, and the gateway ``~/state`` transitions.

Implementation uses ``rosbag2_py`` if available (the normal path on the robot PC); if the
Python bindings are missing it falls back to shelling out to ``ros2 bag record`` for the
same topic list, so a session is never lost for want of the bindings. Disk budget ~2 GB
per 30-min session at 720p30 MJPEG x2 — rotate by starting a fresh bag per episode/session.
"""

from __future__ import annotations

import os
import time

DEFAULT_TOPICS = [
    "/cam1/color/image_raw/compressed",
    "/cam2/color/image_raw/compressed",
    "/joint_states",
    "/gello/joint_states",
    "/gello/joint_states_human",
    "/gripper/gripper_client/target_gripper_width_percent",
    "/gripper/gripper_client/target_gripper_width_percent_human",
    "/gello_ur_bridge/eef/state",
    "/hil_gateway/state",
]


def _session_uri(out_dir, prefix="hil_session"):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return os.path.join(out_dir, "%s_%s" % (prefix, stamp))


def _record_via_rosbag2_py(node, topics, uri):
    """Subscribe to each topic generically and write to a rosbag2 via rosbag2_py."""
    import rclpy  # noqa: F401
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=uri, storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    node.get_logger().info("session recorder -> %s" % uri)

    # Discover each topic's type from the graph, create the bag topic + a raw subscription.
    from rclpy.node import Node  # noqa: F401
    subs = []

    def _make_writer_cb(topic_name):
        def _cb(msg):
            writer.write(topic_name, serialize_message(msg), node.get_clock().now().nanoseconds)
        return _cb

    best_effort = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                             history=QoSHistoryPolicy.KEEP_LAST, depth=10)

    def _try_bind():
        names_types = dict(node.get_topic_names_and_types())
        for t in topics:
            if t in [s[0] for s in subs]:
                continue
            if t not in names_types:
                continue
            type_str = names_types[t][0]
            writer.create_topic(rosbag2_py.TopicMetadata(
                name=t, type=type_str, serialization_format="cdr"))
            from rosidl_runtime_py.utilities import get_message
            msg_type = get_message(type_str)
            node.create_subscription(msg_type, t, _make_writer_cb(t), best_effort)
            subs.append((t, type_str))
            node.get_logger().info("  recording %s [%s]" % (t, type_str))

    # bind now + keep retrying as publishers appear (a timer on the node).
    _try_bind()
    node.create_timer(1.0, _try_bind)
    return writer


def _record_via_cli(topics, uri):  # pragma: no cover - subprocess fallback
    import subprocess
    cmd = ["ros2", "bag", "record", "-o", uri] + list(topics)
    return subprocess.Popen(cmd)


def main(args=None):
    import rclpy
    rclpy.init(args=args)
    node = rclpy.create_node("session_recorder")
    out_dir = node.declare_parameter("out_dir", os.path.expanduser("~/hil_sessions")).value
    topics = node.declare_parameter("topics", DEFAULT_TOPICS).value
    os.makedirs(out_dir, exist_ok=True)
    uri = _session_uri(out_dir)

    proc = None
    writer = None
    try:
        import rosbag2_py  # noqa: F401
        writer = _record_via_rosbag2_py(node, topics, uri)
    except Exception as exc:
        node.get_logger().warn("rosbag2_py unavailable (%r); using `ros2 bag record`" % exc)
        proc = _record_via_cli(topics, uri)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if proc is not None:
            proc.terminate()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
