"""Frozen key constants. These mirror LeRobot names verbatim.

Buffer/DRQ code relies on ``key.startswith(OBS_IMAGE)`` to detect image
observations, so the ``observation.image*`` prefix MUST be preserved.
"""

# --- Observation / action keys (LeRobot-compatible) ---
OBS_STR = "observation"
OBS_PREFIX = OBS_STR + "."
OBS_STATE = OBS_STR + ".state"
OBS_ENV_STATE = OBS_STR + ".environment_state"
OBS_IMAGE = OBS_STR + ".image"  # prefix; buffer keys on startswith(OBS_IMAGE)
OBS_IMAGES = OBS_IMAGE + "s"
OBS_IMAGE_FRONT = OBS_IMAGES + ".front"
OBS_IMAGE_WRIST = OBS_IMAGES + ".wrist"

ACTION = "action"
REWARD = "next.reward"
DONE = "next.done"
TRUNCATED = "next.truncated"

# --- BatchTransition / Transition field names ---
STATE = "state"
NEXT_STATE = "next_state"
COMPLEMENTARY_INFO = "complementary_info"
# SAC update() additionally consumes these (computed at forward-batch prep):
OBSERVATION_FEATURE = "observation_feature"
NEXT_OBSERVATION_FEATURE = "next_observation_feature"
# complementary_info sub-key consumed by the discrete (gripper) critic:
DISCRETE_PENALTY = "discrete_penalty"

# --- Gym (raw, pre-wrapper) obs keys from gym_hil ---
GYM_AGENT_POS = "agent_pos"
GYM_PIXELS = "pixels"
GYM_PIXELS_FRONT = "front"
GYM_PIXELS_WRIST = "wrist"

# --- info dict keys (post intervention-wrapper) ---
INFO_IS_INTERVENTION = "is_intervention"
INFO_TELEOP_ACTION = "teleop_action"
INFO_SUCCEED = "succeed"
INFO_DISCRETE_PENALTY = "discrete_penalty"
INFO_RERECORD_EPISODE = "rerecord_episode"

# Gripper is always the last action dimension. Continuous part is action[..., :-1];
# the gripper index dim passes through unnormalized. (LeRobot DISCRETE_DIMENSION_INDEX = -1)
DISCRETE_DIMENSION_INDEX = -1
