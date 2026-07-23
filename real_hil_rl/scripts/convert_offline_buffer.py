"""convert_offline_buffer.py — LeRobot v3 -> demos.pt schema v1 (DESIGN §8 M1, §3.1).

Rebuilds the offline RL buffer with **7D** actions ``[dx,dy,dz, wx,wy,wz, g]``:
per-tick base-frame TCP position delta (``/step_size``) + axis-angle rotation delta
(``/rot_step_size``) + discrete gripper class, from the same validated FK
(``realhil.kinematics``, the numpy port of ``artifacts/hilserl/joint_to_ee.py``).
★ 7D rebuild is REQUIRED before any online run (DECISIONS #2) — the rescued 4D buffer
is superseded.

lerobot import is allowed HERE ONLY (dataset video decode, [lerobot] extra). The output
demos.pt matches ``hilrl.rlpd.ReplayBuffer.from_pt`` schema v1 EXACTLY (built as a plain
dict so this script needs neither hilrl nor scipy — runs in the lerobot venv).

Run (lerobot venv, py3.12)::

    /home/theo_lab/lerobot/.venv/bin/python \
        real_hil_rl/scripts/convert_offline_buffer.py \
        --dataset real_hil_rl/artifacts/hilserl/banana_rl_lerobot \
        --out real_hil_rl/data/demos.pt

Flags:
  --step-size-renorm   DECISIONS #11 escape hatch: renormalize step_size := v_max_policy/30
                       (default OFF; changes ONLY the position normalization, not rotation).

--------------------------------------------------------------------------------------
chosen normalization constants (recorded in CONTRACTS.md §1):
  step_size     = 0.05  m/tick   (FROZEN, DECISIONS #21 — position delta ÷ 0.05)
  rot_step_size = 0.12  rad/tick (M1 choice — axis-angle delta ÷ 0.12)

rot_step_size rationale: measured per-tick rotation deltas in the 51-demo buffer are
p99 = 0.030 rad (1.72 deg), max = 0.061 rad (3.47 deg). Dividing by 0.12 places the demo
rotation deltas at p99 ~= 0.25, max ~= 0.50 of the tanh range — the SAME normalized
footprint the position dims occupy under step_size=0.05 (pos p99 ~= 0.21, max ~= 0.45),
with zero saturation (frac |a|>1 == 0). a=1 then corresponds to 0.12 rad/tick ~= 3.6 rad/s
~= 206 deg/s wrist speed, a plausible upper bound for GELLO-clutch human interventions,
leaving ~2x headroom above the demo motion. Symmetric position/rotation action scale is
convenient for the shared SAC Gaussian actor.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

# realhil.kinematics is numpy-only; make it importable without pip-installing realhil.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from realhil.kinematics import axis_angle_delta, fk_batch  # noqa: E402

# ---------------------------------------------------------------- config
STEP_SIZE = 0.05            # m/tick — position normalization (DECISIONS #21)
ROT_STEP_SIZE = 0.12        # rad/tick — axis-angle normalization (M1 choice)
V_MAX_POLICY = 0.08         # for --step-size-renorm (= v_max_policy/30)
GRIP_EPS = 0.03             # deadzone on Δgrip_pos for discrete gripper class
GRIPPER_CLOSE, GRIPPER_STAY, GRIPPER_OPEN = 0.0, 1.0, 2.0
SUCCESS_THRESHOLD = 0.5     # dataset next.reward is already thresholded (1.0 where prob>0.7)
IMG = 128

STATE_KEY = "observation.state"
CAM1_KEY = "observation.images.cam1"
CAM2_KEY = "observation.images.cam2"
STATE_KEYS = [STATE_KEY, CAM1_KEY, CAM2_KEY]
IMAGE_KEYS = {CAM1_KEY, CAM2_KEY}


def float_img_to_uint8(t: torch.Tensor) -> torch.Tensor:
    """float32 [0,1] CHW -> uint8 [0,255] CHW, BYTE-PARITY with the classifier + rescued
    buffer (CONTRACTS §2, frozen decision: TRUNCATE everywhere, no rounding).

    ``artifacts/hilserl/build_offline_buffer.py:117`` used ``(x*255).astype(uint8)`` — a
    C-style TRUNCATION toward zero. Rounding here would be 1-LSB off on ~49% of pixels vs
    the frames the reward classifier trained on and vs the M3 deploy obs path (obs.py,
    also truncation). Do NOT reintroduce ``.round()``."""
    return t.mul(255.0).clamp(0, 255).to(torch.uint8)


def discrete_gripper(grip: np.ndarray) -> np.ndarray:
    """grip_pos (N,) -> per-frame discrete gripper class (N,).

    grip_pos increases when closing, decreases when opening; command at frame t
    reproduces grip[t]->grip[t+1]. Last frame = STAY. Identical to the rescued
    build_offline_buffer.py rule (GRIP_EPS=0.03)."""
    n = len(grip)
    cls = np.full(n, GRIPPER_STAY, dtype=np.float32)
    if n >= 2:
        dg = np.diff(grip)
        cls[:-1] = np.where(dg > GRIP_EPS, GRIPPER_CLOSE, np.where(dg < -GRIP_EPS, GRIPPER_OPEN, GRIPPER_STAY))
    return cls


def build_episode_actions(states: np.ndarray, step_size: float, rot_step_size: float) -> np.ndarray:
    """(n,7) states -> (n,7) actions [dx,dy,dz,wx,wy,wz,g].

    Continuous dims for the LAST frame of the episode are 0 (no successor); gripper is
    the discrete class of that frame (STAY). Uses FK on the joint state (states[:,:6])."""
    n = len(states)
    q = states[:, :6]
    actions = np.zeros((n, 7), dtype=np.float32)
    if n >= 2:
        pos = fk_batch(q)[:, :3, 3]                       # (n,3) metres, base frame
        actions[:-1, :3] = np.diff(pos, axis=0) / step_size
        for t in range(n - 1):
            actions[t, 3:6] = axis_angle_delta(q[t], q[t + 1]) / rot_step_size
    actions[:, 6] = discrete_gripper(states[:, 6])
    return actions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.path.join(
        os.path.dirname(_HERE), "artifacts", "hilserl", "banana_rl_lerobot"),
        help="Local root of the LeRobot v3 dataset (banana_rl_lerobot).")
    ap.add_argument("--repo-id", default="theo/banana_in_pot_rl")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(_HERE), "data", "demos.pt"))
    ap.add_argument("--step-size-renorm", action="store_true",
                    help="DECISIONS #11: renormalize step_size := v_max_policy/30 (position only).")
    ap.add_argument("--v-max-policy", type=float, default=V_MAX_POLICY)
    args = ap.parse_args()

    step_size = STEP_SIZE
    if args.step_size_renorm:
        step_size = args.v_max_policy / 30.0
        print(f"[convert] --step-size-renorm ON: step_size = {step_size:.6f} m/tick "
              f"(= v_max_policy {args.v_max_policy}/30); rotation unchanged.")
    rot_step_size = ROT_STEP_SIZE

    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

    print(f"[convert] loading dataset root={args.dataset}")
    ds = LeRobotDataset(args.repo_id, root=args.dataset)
    from_idx = ds.meta.episodes["dataset_from_index"]
    to_idx = ds.meta.episodes["dataset_to_index"]
    n_ep = ds.meta.total_episodes
    n_frames = ds.meta.total_frames
    print(f"[convert] {n_ep} episodes, {n_frames} frames")

    # Pre-allocate (heavy: ~2 GB per image tensor at 21524x3x128x128 uint8).
    states_img = {CAM1_KEY: torch.empty((n_frames, 3, IMG, IMG), dtype=torch.uint8),
                  CAM2_KEY: torch.empty((n_frames, 3, IMG, IMG), dtype=torch.uint8)}
    states_vec = torch.empty((n_frames, 7), dtype=torch.float32)
    actions = torch.empty((n_frames, 7), dtype=torch.float32)
    rewards = torch.zeros((n_frames,), dtype=torch.float32)
    dones = torch.zeros((n_frames,), dtype=torch.bool)       # terminated (success onset)
    truncateds = torch.zeros((n_frames,), dtype=torch.bool)  # timeout (episode end)
    # next_state index map: successor frame, or self at episode boundary.
    next_idx = np.arange(n_frames, dtype=np.int64)

    grip_counts = np.zeros(3, dtype=int)
    episode_lengths = []
    n_success_ep = 0

    for ep in range(n_ep):
        lo, hi = int(from_idx[ep]), int(to_idx[ep])
        idxs = list(range(lo, hi))
        n = len(idxs)
        episode_lengths.append(n)

        states = np.zeros((n, 7), dtype=np.float32)
        orig_reward = np.zeros(n, dtype=np.float32)
        for j, i in enumerate(idxs):
            f = ds[i]
            states[j] = f[STATE_KEY].numpy()
            states_img[CAM1_KEY][i] = float_img_to_uint8(f[CAM1_KEY])
            states_img[CAM2_KEY][i] = float_img_to_uint8(f[CAM2_KEY])
            orig_reward[j] = float(f["next.reward"].item())
        states_vec[lo:hi] = torch.from_numpy(states)

        ep_actions = build_episode_actions(states, step_size, rot_step_size)
        actions[lo:hi] = torch.from_numpy(ep_actions)
        for c in (GRIPPER_CLOSE, GRIPPER_STAY, GRIPPER_OPEN):
            grip_counts[int(c)] += int((ep_actions[:, 6] == c).sum())

        # --- terminal-sparse reward + terminated/truncated (CONTRACTS §5) ---
        # reward = 1 ONLY at the success onset (first frame with dataset reward>thr);
        # terminated(done)=True there; the episode's last frame is a truncation boundary.
        succ = np.where(orig_reward > SUCCESS_THRESHOLD)[0]
        onset = int(succ[0]) if len(succ) else None
        if onset is not None:
            n_success_ep += 1
            rewards[lo + onset] = 1.0
            dones[lo + onset] = True
        # Episode end is a boundary; mark truncated unless that frame is the terminated
        # onset (mutually exclusive except the rare onset==last case, harmless).
        last = hi - 1
        if not bool(dones[last]):
            truncateds[last] = True

        # next_state map: successor within episode; self at any boundary (done|trunc).
        for k in range(lo, hi):
            is_boundary = bool(dones[k]) or bool(truncateds[k])
            next_idx[k] = k if (is_boundary or k == hi - 1) else k + 1

    # Build next_states by gather (transient extra memory).
    next_idx_t = torch.from_numpy(next_idx)
    next_states = {
        CAM1_KEY: states_img[CAM1_KEY][next_idx_t].clone(),
        CAM2_KEY: states_img[CAM2_KEY][next_idx_t].clone(),
        STATE_KEY: states_vec[next_idx_t].clone(),
    }
    states = {CAM1_KEY: states_img[CAM1_KEY], CAM2_KEY: states_img[CAM2_KEY], STATE_KEY: states_vec}

    comp = {
        "discrete_penalty": torch.zeros((n_frames,), dtype=torch.float32),
        "is_intervention": torch.zeros((n_frames,), dtype=torch.bool),
    }

    payload = {
        "format_version": 1,
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "truncateds": truncateds,
        "next_states": next_states,
        "complementary_info": comp,
        # Sidecar metadata (ignored by ReplayBuffer.from_pt; read by validate_demos.py).
        "_meta": {
            "converter": "convert_offline_buffer.py",
            "action_dim": 7,
            "action_layout": ["dx", "dy", "dz", "wx", "wy", "wz", "g"],
            "step_size": step_size,
            "rot_step_size": rot_step_size,
            "step_size_renorm": bool(args.step_size_renorm),
            "gripper_classes": {"close": 0, "stay": 1, "open": 2},
            "grip_eps": GRIP_EPS,
            "n_episodes": n_ep,
            "n_frames": n_frames,
            "episode_lengths": episode_lengths,
            "n_success_episodes": n_success_ep,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(payload, args.out)

    cont = actions[:, :6].numpy()
    size_gb = os.path.getsize(args.out) / 1e9
    print("\n==== CONVERSION SUMMARY (7D) ====")
    print(f"  out              : {args.out}  ({size_gb:.2f} GB)")
    print(f"  transitions      : {n_frames}  episodes: {n_ep}")
    print(f"  step_size        : {step_size}   rot_step_size: {rot_step_size}")
    print(f"  reward.sum       : {float(rewards.sum()):.0f}  (terminal-sparse; == success episodes)")
    print(f"  dones(term).sum  : {int(dones.sum())}   truncateds.sum: {int(truncateds.sum())}")
    print(f"  gripper counts   : close={grip_counts[0]} stay={grip_counts[1]} open={grip_counts[2]}")
    print(f"  |action[:6]| max : {np.abs(cont).max():.4f}  (tanh bound = 1.0)")
    print(f"  frac |a|>1       : {float((np.abs(cont) > 1.0).mean()):.4f}")
    for d, nm in enumerate(["dx", "dy", "dz", "wx", "wy", "wz"]):
        print(f"    {nm}: min={cont[:, d].min():+.4f} max={cont[:, d].max():+.4f} "
              f"p99|.|={np.percentile(np.abs(cont[:, d]), 99):.4f}")


if __name__ == "__main__":
    main()
