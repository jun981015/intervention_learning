"""
convert_demos.py — Convert a LeRobotDataset to a plain .pt file for hil-rl.

Runs INSIDE the LeRobot environment:
    cd /home/theo_lab/lerobot && uv run --no-sync python /home/theo_lab/hil-rl/scripts/convert_demos.py

Output schema (FROZEN — matches buffer.from_pt expectations):
    {
        "format_version": 1,
        "states":    {key: Tensor(N, ...)},   # images uint8 (N,3,128,128), state float32 (N,18)
        "actions":   Tensor(N, 4) float32,
        "rewards":   Tensor(N,)   float32,
        "dones":     Tensor(N,)   bool,
        "truncateds":Tensor(N,)   bool,
        "next_states": {key: Tensor(N, ...)},  # same dtypes as states
        "complementary_info": {
            "discrete_penalty": Tensor(N,) float32,
            "is_intervention":  Tensor(N,) bool,
        }
    }

Semantics replicate LeRobot buffer._lerobotdataset_to_transitions:
  - done inferred from episode boundary when next.done not present in dataset
  - truncated = done  (truncation not distinguished in lerobot format yet)
  - terminal next_state = current_state (last frame of episode)
  - images: float32 [0,1] CHW -> uint8 [0,255] CHW (mul 255, round, clamp)
"""

import argparse
import logging
import os
import sys
import warnings

import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# Keys to include as state observations
STATE_KEYS = [
    "observation.state",
    "observation.images.front",
    "observation.images.wrist",
]

IMAGE_KEYS = {"observation.images.front", "observation.images.wrist"}

DONE_KEY = "next.done"
REWARD_KEY = "next.reward"
ACTION_KEY = "action"
COMP_INFO_PREFIX = "complementary_info."


def float_img_to_uint8(t: torch.Tensor) -> torch.Tensor:
    """Convert float32 [0,1] CHW image tensor to uint8 [0,255] CHW."""
    return t.mul(255.0).round().clamp(0, 255).to(torch.uint8)


def check_no_nans(tensors: dict, label: str) -> None:
    for key, t in tensors.items():
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            if torch.isnan(t).any():
                raise ValueError(f"NaN detected in {label}['{key}']")


def convert(repo_id: str, out_path: str, root: str | None) -> None:
    # ------------------------------------------------------------------ #
    # 1. Load dataset                                                      #
    # ------------------------------------------------------------------ #
    log.info(f"Loading dataset '{repo_id}' (root={root or 'HF cache'})")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    kwargs: dict = {"repo_id": repo_id}
    if root is not None:
        kwargs["root"] = root
    dataset = LeRobotDataset(**kwargs)

    num_frames = len(dataset)
    num_episodes = dataset.num_episodes
    log.info(f"Dataset: {num_frames} frames, {num_episodes} episodes")

    if num_frames == 0:
        raise ValueError("Dataset is empty.")

    # ------------------------------------------------------------------ #
    # 2. Inspect first sample                                              #
    # ------------------------------------------------------------------ #
    sample0 = dataset[0]
    sample_keys = set(sample0.keys())

    # Validate action dimension
    action0 = sample0[ACTION_KEY]
    if action0.shape != torch.Size([4]):
        if action0.shape == torch.Size([3]):
            raise RuntimeError(
                "ABORT: dataset actions are 3-dimensional (no gripper). "
                "The hil-rl schema requires 4-dim actions. "
                "Please check the dataset or update the schema."
            )
        else:
            raise RuntimeError(
                f"ABORT: unexpected action shape {action0.shape}. Expected (4,)."
            )

    # Check for done key
    has_done_key = DONE_KEY in sample_keys
    if not has_done_key:
        log.info("'next.done' key not found in dataset — inferring done from episode boundaries.")

    # Check for complementary_info keys
    comp_keys_in_dataset = [k for k in sample_keys if k.startswith(COMP_INFO_PREFIX)]
    has_discrete_penalty = f"{COMP_INFO_PREFIX}discrete_penalty" in sample_keys
    has_is_intervention = f"{COMP_INFO_PREFIX}is_intervention" in sample_keys

    if not has_discrete_penalty:
        warnings.warn(
            "Dataset has no 'complementary_info.discrete_penalty'. "
            "Filling with zeros. SAC discrete-critic loss tolerates absence but schema requires the key.",
            stacklevel=1,
        )

    if not has_is_intervention:
        log.info("No 'complementary_info.is_intervention' in dataset — filling with all-False.")

    # Validate that state keys exist
    for key in STATE_KEYS:
        if key not in sample_keys:
            raise RuntimeError(
                f"ABORT: expected state key '{key}' not found in dataset. "
                f"Available keys: {sorted(sample_keys)}"
            )

    # ------------------------------------------------------------------ #
    # 3. Iterate and build transitions                                      #
    # ------------------------------------------------------------------ #
    # Pre-allocate lists
    states_list: dict[str, list] = {k: [] for k in STATE_KEYS}
    actions_list: list = []
    rewards_list: list = []
    dones_list: list = []
    truncateds_list: list = []
    next_states_list: dict[str, list] = {k: [] for k in STATE_KEYS}
    discrete_penalty_list: list = []
    is_intervention_list: list = []

    log.info("Converting transitions …")
    for i in tqdm(range(num_frames)):
        current_sample = dataset[i]

        # --- state ---
        for key in STATE_KEYS:
            val = current_sample[key]
            if key in IMAGE_KEYS:
                val = float_img_to_uint8(val)  # (3, H, W) uint8
            states_list[key].append(val)

        # --- action ---
        actions_list.append(current_sample[ACTION_KEY].float())

        # --- reward ---
        rewards_list.append(float(current_sample[REWARD_KEY].item()))

        # --- done ---
        if has_done_key:
            done = bool(current_sample[DONE_KEY].item())
        else:
            done = False
            if i == num_frames - 1:
                done = True
            elif dataset[i + 1]["episode_index"] != current_sample["episode_index"]:
                done = True

        # --- truncated = done (matching lerobot semantics) ---
        truncated = done
        dones_list.append(done)
        truncateds_list.append(truncated)

        # --- next_state ---
        if not done and i < num_frames - 1:
            next_sample = dataset[i + 1]
            if next_sample["episode_index"] == current_sample["episode_index"]:
                for key in STATE_KEYS:
                    val = next_sample[key]
                    if key in IMAGE_KEYS:
                        val = float_img_to_uint8(val)
                    next_states_list[key].append(val)
            else:
                # Shouldn't happen if done logic is correct, but guard anyway
                for key in STATE_KEYS:
                    next_states_list[key].append(states_list[key][-1])
        else:
            # Terminal: next_state = current_state (last frame of episode)
            for key in STATE_KEYS:
                next_states_list[key].append(states_list[key][-1])

        # --- complementary_info ---
        if has_discrete_penalty:
            discrete_penalty_list.append(float(current_sample[f"{COMP_INFO_PREFIX}discrete_penalty"].item()))
        else:
            discrete_penalty_list.append(0.0)

        if has_is_intervention:
            is_intervention_list.append(bool(current_sample[f"{COMP_INFO_PREFIX}is_intervention"].item()))
        else:
            is_intervention_list.append(False)

    # ------------------------------------------------------------------ #
    # 4. Stack into tensors                                                #
    # ------------------------------------------------------------------ #
    log.info("Stacking tensors …")

    states_tensors: dict[str, torch.Tensor] = {}
    for key in STATE_KEYS:
        if key in IMAGE_KEYS:
            states_tensors[key] = torch.stack(states_list[key])  # (N, 3, H, W) uint8
        else:
            states_tensors[key] = torch.stack(states_list[key]).float()  # (N, D) float32

    next_states_tensors: dict[str, torch.Tensor] = {}
    for key in STATE_KEYS:
        if key in IMAGE_KEYS:
            next_states_tensors[key] = torch.stack(next_states_list[key])
        else:
            next_states_tensors[key] = torch.stack(next_states_list[key]).float()

    actions_tensor = torch.stack(actions_list)            # (N, 4) float32
    rewards_tensor = torch.tensor(rewards_list, dtype=torch.float32)   # (N,)
    dones_tensor = torch.tensor(dones_list, dtype=torch.bool)          # (N,)
    truncateds_tensor = torch.tensor(truncateds_list, dtype=torch.bool)  # (N,)
    discrete_penalty_tensor = torch.tensor(discrete_penalty_list, dtype=torch.float32)  # (N,)
    is_intervention_tensor = torch.tensor(is_intervention_list, dtype=torch.bool)       # (N,)

    # ------------------------------------------------------------------ #
    # 5. Sanity assertions                                                 #
    # ------------------------------------------------------------------ #
    N = num_frames
    assert actions_tensor.shape == (N, 4), f"Actions shape mismatch: {actions_tensor.shape}"
    for key in IMAGE_KEYS:
        assert states_tensors[key].dtype == torch.uint8, f"{key} not uint8"
        assert states_tensors[key].min() >= 0 and states_tensors[key].max() <= 255
        assert states_tensors[key].shape == (N, 3, 128, 128), f"{key} shape: {states_tensors[key].shape}"
    assert states_tensors["observation.state"].dtype == torch.float32
    assert rewards_tensor.shape == (N,)
    assert dones_tensor.shape == (N,)
    assert discrete_penalty_tensor.shape == (N,)
    assert is_intervention_tensor.shape == (N,)

    # No NaN checks
    check_no_nans(states_tensors, "states")
    check_no_nans({"actions": actions_tensor, "rewards": rewards_tensor}, "root")
    assert not torch.isnan(rewards_tensor).any(), "NaN in rewards"
    assert not torch.isnan(actions_tensor).any(), "NaN in actions"

    log.info("All sanity assertions passed.")

    # ------------------------------------------------------------------ #
    # 6. Assemble and save                                                  #
    # ------------------------------------------------------------------ #
    payload = {
        "format_version": 1,
        "states": states_tensors,
        "actions": actions_tensor,
        "rewards": rewards_tensor,
        "dones": dones_tensor,
        "truncateds": truncateds_tensor,
        "next_states": next_states_tensors,
        "complementary_info": {
            "discrete_penalty": discrete_penalty_tensor,
            "is_intervention": is_intervention_tensor,
        },
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(payload, out_path)

    file_size_mb = os.path.getsize(out_path) / 1024 / 1024
    intervention_count = int(is_intervention_tensor.sum().item())
    reward_sum = float(rewards_tensor.sum().item())

    # ------------------------------------------------------------------ #
    # 7. Summary                                                           #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("CONVERSION SUMMARY")
    print("=" * 60)
    print(f"  N transitions    : {N}")
    print(f"  Num episodes     : {num_episodes}")
    print(f"  Reward sum       : {reward_sum:.1f}  (≈ number of successes)")
    print(f"  Intervention cnt : {intervention_count}")
    print(f"  File size        : {file_size_mb:.2f} MB")
    print(f"  Output path      : {out_path}")
    print("\n  States:")
    for k, t in states_tensors.items():
        print(f"    {k}: shape={tuple(t.shape)}, dtype={t.dtype}")
    print(f"\n  Actions: shape={tuple(actions_tensor.shape)}, dtype={actions_tensor.dtype}")
    print(f"  Rewards: shape={tuple(rewards_tensor.shape)}, dtype={rewards_tensor.dtype}")
    print(f"  Dones:   shape={tuple(dones_tensor.shape)}, dtype={dones_tensor.dtype}")
    print(f"  Truncateds: shape={tuple(truncateds_tensor.shape)}, dtype={truncateds_tensor.dtype}")
    print("\n  Next States:")
    for k, t in next_states_tensors.items():
        print(f"    {k}: shape={tuple(t.shape)}, dtype={t.dtype}")
    print("\n  Complementary Info:")
    for k, t in payload["complementary_info"].items():
        print(f"    {k}: shape={tuple(t.shape)}, dtype={t.dtype}")
    print("=" * 60)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert LeRobotDataset to .pt transitions file.")
    parser.add_argument(
        "--repo-id",
        default="lilkm/pick_cube_franka_panda_30",
        help="HuggingFace repo-id of the LeRobotDataset",
    )
    parser.add_argument(
        "--out",
        default="/home/theo_lab/hil-rl/data/demos.pt",
        help="Output .pt file path",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Optional local root directory for the dataset",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(repo_id=args.repo_id, out_path=args.out, root=args.root)
