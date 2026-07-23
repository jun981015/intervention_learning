"""hil_bringup.launch.py — HIL bring-up launch (DESIGN §3.3, §3.8, §4.1). py3.10 syntax.

Brings up the gateway + session recorder (+ optional mock bridge) alongside the UNCHANGED
gello_software stack, applying the two critical topic REMAPS that make the gateway the
SOLE publisher of the real topics (NO gello code changes — launch remaps only):

  * gello_publisher_node:  /gello/joint_states -> /gello/joint_states_human   (joint MUX)
  * gello gripper bridge:  <gripper target>    -> ..._human                   (gripper MUX §3.8)

Args:
  use_mock_bridge (default "true")  -> our build-free mock_bridge_node (robot-free tests).
      "false" expects the real gello_ur_bridge (control_mode:=eef) to be launched
      separately (e.g. via ur7e_gello_eef_mock.launch.py) — see DESIGN §8 M4.
  record (default "true")           -> start the full-res session recorder (§4.8).

The gello nodes are launched as Node actions (with remaps) so the remaps live here, not in
the submodule. Requires the gello colcon overlay + this repo's ros2/ dir on PYTHONPATH /
sourced; our own nodes are plain scripts run via ExecuteProcess.
"""

from __future__ import annotations

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression

try:
    from launch_ros.actions import Node
    _HAVE_LAUNCH_ROS = True
except Exception:  # pragma: no cover
    _HAVE_LAUNCH_ROS = False

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROS2 = os.path.dirname(_HERE)

GRIPPER_TOPIC = "/gripper/gripper_client/target_gripper_width_percent"


def _script(name):
    return os.path.join(_ROS2, name)


def generate_launch_description():
    use_mock = LaunchConfiguration("use_mock_bridge")
    record = LaunchConfiguration("record")

    ui = LaunchConfiguration("ui")

    ld = LaunchDescription()
    ld.add_action(DeclareLaunchArgument("use_mock_bridge", default_value="true"))
    ld.add_action(DeclareLaunchArgument("record", default_value="true"))
    # M5: start the PyQt5 intervention UI + status relay (set ui:=false for headless /
    # SSH-only operation — use hil_console.py as the fallback in that case).
    ld.add_action(DeclareLaunchArgument("ui", default_value="true"))

    # --- our nodes (plain scripts) ---
    ld.add_action(ExecuteProcess(
        cmd=["python3", _script("hil_gateway_node.py")],
        name="hil_gateway", output="screen"))

    ld.add_action(ExecuteProcess(
        condition=IfCondition(use_mock),
        cmd=["python3", _script("mock_bridge_node.py")],
        name="mock_gello_ur_bridge", output="screen"))

    ld.add_action(ExecuteProcess(
        condition=IfCondition(record),
        cmd=["python3", _script("session_recorder.py")],
        name="session_recorder", output="screen"))

    # --- M5: status relay + PyQt5 intervention UI (owned by M5) ---------------------
    # The relay folds gateway ~/state + bridge ~/eef/state + actor /hil_actor_stats into
    # /hil_status (the UI's single status source). It is cheap + robot-free, so it always
    # runs. The UI is gated by ui:=true; for SSH-only operation set ui:=false and run
    # ros2/hil_console.py in a terminal instead (the headless fallback).
    ld.add_action(ExecuteProcess(
        condition=IfCondition(ui),
        cmd=["python3", _script("hil_status_relay_node.py")],
        name="hil_status_relay", output="screen"))
    ld.add_action(ExecuteProcess(
        condition=IfCondition(ui),
        cmd=["python3", _script("hil_ui_node.py")],
        name="hil_ui", output="screen"))

    # --- gello stack with the two mandatory remaps (unchanged submodule code) ---
    if _HAVE_LAUNCH_ROS:
        # NOTE: executable names are the gello setup.py console_scripts
        # (gello_publisher / gello_gripper_bridge / gello_ur_bridge) — NOT the module
        # names (*_node). A wrong executable silently fails to launch, so the mandatory
        # mux remaps never apply and raw GELLO could dual-write /gello/joint_states.
        ld.add_action(GroupAction([
            # joint MUX: raw GELLO leader -> _human (gateway becomes sole /gello/joint_states)
            Node(package="ur_gello_bringup", executable="gello_publisher",
                 name="gello_publisher_node", output="screen",
                 remappings=[("/gello/joint_states", "/gello/joint_states_human")]),
            # gripper MUX (§3.8): gello gripper bridge output -> _human
            Node(package="ur_gello_bringup", executable="gello_gripper_bridge",
                 name="gello_gripper_bridge", output="screen",
                 remappings=[(GRIPPER_TOPIC, GRIPPER_TOPIC + "_human")]),
            # Real bridge (eef mode) ONLY when not using the mock. control_mode:=eef.
            Node(package="ur_gello_bringup", executable="gello_ur_bridge",
                 name="gello_ur_bridge", output="screen",
                 condition=UnlessCondition(use_mock),
                 parameters=[{"control_mode": "eef"}]),
        ]))

    return ld
