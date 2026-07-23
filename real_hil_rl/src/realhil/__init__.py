"""realhil — real-world HIL-SERL on UR7e + GELLO (DESIGN.md).

Thin real-robot layer over the ``hilrl`` core (path dep). This package holds the
actor-side env + wrappers + reward + run loops; the ROS 2 gateway lives in the
sibling ``ros2/`` tree (separate interpreter, see CONTRACTS.md).

Action space is 7D — [dx, dy, dz, wx, wy, wz, g] — frozen in CONTRACTS.md §"Action
space". Continuous dims = 6 (TCP delta + axis-angle rotation delta), discrete dim = 1
(gripper class). All milestone stubs below reference the CONTRACTS.md sections they
must satisfy.
"""

__version__ = "0.1.0"

# 7D action-space constants — the single source of truth for the package skeleton.
# (Numeric contract is frozen in CONTRACTS.md; these mirror it for import-time use.)
ACTION_DIM = 7            # [dx, dy, dz, wx, wy, wz, g]
CONTINUOUS_ACTION_DIM = 6  # dx, dy, dz, wx, wy, wz
DISCRETE_DIMENSION_INDEX = -1  # gripper class, matches hilrl.core.constants
STATE_DIM = 7            # UR q1..q6 + gripper position
STEP_SIZE = 0.05        # meters; a_xyz * STEP_SIZE = commanded TCP delta (DECISIONS #21)
CONTROL_HZ = 30         # camera-frame master clock (DESIGN §4.1c)
IMAGE_HW = (128, 128)   # full-frame resize, no crop
