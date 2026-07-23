"""validate_demos.py — demos.pt gate (DESIGN §8 M1, §4.7).

Runs in the hilrl env (torch + hilrl). Asserts on the converted 7D buffer:
  * schema v1, keys, dtypes;
  * 51 episodes / 21524 transitions;
  * state shape 7, action shape 7, images uint8 (N,3,128,128) in [0,255];
  * no NaN / Inf;
  * per-tick delta continuity (bounded, no blow-ups);
  * gripper discrete-class counts == 245 / 21046 / 233;
  * terminal-sparse reward pattern (reward in {0,1}, nonzero only where terminated,
    reward.sum == number of terminated == success episodes);
  * continuous action range within the tanh bound [-1, 1];
  * CAPACITY-vs-size asserts (§4.7: offline_buffer_capacity > len(demos) + headroom);
  * loads into ``hilrl.rlpd.ReplayBuffer`` with ZERO truncation (len == 21524) and a
    sampled batch has the right shapes (action [B,7], images [B,3,128,128]);
  * reports the loaded offline-buffer RAM footprint.

Also usable on live sessions (M6.6) to compare a live action distribution vs offline.

Run::

    mujoco_hil_rl/.venv/bin/python real_hil_rl/scripts/validate_demos.py \
        --demos real_hil_rl/data/demos.pt \
        --config real_hil_rl/configs/train_banana_ur7e.json
"""

from __future__ import annotations

import argparse
import os
import resource
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

EXPECTED_EPISODES = 51
EXPECTED_TRANSITIONS = 21524
EXPECTED_GRIPPER_COUNTS = {0: 245, 1: 21046, 2: 233}  # close / stay / open
STATE_KEY = "observation.state"
IMG_KEYS = ["observation.images.cam1", "observation.images.cam2"]
CAPACITY_HEADROOM = 1000  # minimum spare slots demanded above len(demos)

_fail = 0


def check(cond: bool, msg: str) -> None:
    global _fail
    status = "PASS" if cond else "FAIL"
    if not cond:
        _fail += 1
    print(f"  [{status}] {msg}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default=os.path.join(os.path.dirname(_HERE), "data", "demos.pt"))
    ap.add_argument("--config", default=os.path.join(os.path.dirname(_HERE), "configs", "train_banana_ur7e.json"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    print(f"=== validate_demos: {args.demos} ===")
    payload = torch.load(args.demos, map_location="cpu", weights_only=False)

    # ---- schema ----
    check(payload.get("format_version") == 1, "format_version == 1")
    states = payload["states"]
    next_states = payload["next_states"]
    actions = payload["actions"]
    rewards = payload["rewards"]
    dones = payload["dones"]
    truncateds = payload["truncateds"]
    comp = payload.get("complementary_info") or {}
    meta = payload.get("_meta", {})

    expected_keys = {STATE_KEY, *IMG_KEYS}
    check(set(states.keys()) == expected_keys, f"state keys == {sorted(expected_keys)}")
    check(set(next_states.keys()) == expected_keys, "next_state keys match")

    n = actions.shape[0]
    # ---- counts ----
    check(n == EXPECTED_TRANSITIONS, f"transitions == {EXPECTED_TRANSITIONS} (got {n})")
    if meta:
        check(meta.get("n_episodes") == EXPECTED_EPISODES, f"_meta.n_episodes == {EXPECTED_EPISODES}")
        check(len(meta.get("episode_lengths", [])) == EXPECTED_EPISODES, "51 episode_lengths recorded")
        check(sum(meta.get("episode_lengths", [])) == n, "episode_lengths sum == transitions")
    check(int(truncateds.sum()) == EXPECTED_EPISODES,
          f"truncated boundaries == {EXPECTED_EPISODES} episodes (got {int(truncateds.sum())})")

    # ---- shapes / dtypes ----
    check(tuple(actions.shape) == (n, 7), f"action shape == ({n}, 7)")
    check(actions.dtype == torch.float32, "action dtype float32")
    check(tuple(states[STATE_KEY].shape) == (n, 7), f"state shape == ({n}, 7)")
    check(states[STATE_KEY].dtype == torch.float32, "state dtype float32")
    for k in IMG_KEYS:
        check(tuple(states[k].shape) == (n, 3, 128, 128), f"{k} shape == ({n},3,128,128)")
        check(states[k].dtype == torch.uint8, f"{k} dtype uint8")
        check(int(states[k].min()) >= 0 and int(states[k].max()) <= 255, f"{k} in [0,255]")

    # ---- no NaN / Inf ----
    finite_ok = True
    for name, t in [("actions", actions), ("rewards", rewards), (STATE_KEY, states[STATE_KEY]),
                    ("next." + STATE_KEY, next_states[STATE_KEY])]:
        if not torch.isfinite(t).all():
            finite_ok = False
    check(finite_ok, "no NaN/Inf in actions/rewards/state")

    # ---- gripper class counts ----
    g = actions[:, 6]
    counts = {c: int((g == c).sum()) for c in (0, 1, 2)}
    check(counts == EXPECTED_GRIPPER_COUNTS, f"gripper counts {counts} == {EXPECTED_GRIPPER_COUNTS}")
    check(int((g == 0).sum() + (g == 1).sum() + (g == 2).sum()) == n, "all gripper values in {0,1,2}")

    # ---- terminal-sparse reward ----
    uniq = set(torch.unique(rewards).tolist())
    check(uniq.issubset({0.0, 1.0}), f"reward values subset of {{0,1}} (got {sorted(uniq)})")
    n_term = int(dones.sum())
    check(float(rewards.sum()) == float(n_term), f"reward.sum ({float(rewards.sum()):.0f}) == #terminated ({n_term})")
    # nonzero reward only at terminated steps (terminal-sparse)
    nonzero_reward = rewards > 0
    check(bool((nonzero_reward <= dones).all()), "reward>0 only at terminated (done) steps")
    if meta:
        check(n_term == meta.get("n_success_episodes"),
              f"#terminated == _meta.n_success_episodes ({meta.get('n_success_episodes')})")

    # ---- continuous action range vs tanh ----
    cont = actions[:, :6]
    amax = float(cont.abs().max())
    check(amax <= 1.0 + 1e-6, f"|action[:6]| max ({amax:.4f}) <= 1.0 (tanh bound)")
    frac = float((cont.abs() > 1.0).float().mean())
    check(frac == 0.0, f"frac |a|>1 == 0 (got {frac:.4f})")

    # ---- delta continuity (bounded per-tick step magnitudes) ----
    step_mag = cont[:, :3].norm(dim=1)
    rot_mag = cont[:, 3:6].norm(dim=1)
    check(float(step_mag.max()) < 2.0, f"pos-delta magnitude bounded (max {float(step_mag.max()):.3f})")
    check(float(rot_mag.max()) < 2.0, f"rot-delta magnitude bounded (max {float(rot_mag.max()):.3f})")

    # ---- capacity asserts (§4.7) ----
    offline_cap = _read_offline_capacity(args.config)
    if offline_cap is not None:
        check(offline_cap >= 60000, f"offline_buffer_capacity ({offline_cap}) >= 60000 (§4.7)")
        check(offline_cap > n + CAPACITY_HEADROOM,
              f"offline_buffer_capacity ({offline_cap}) > len(demos)+{CAPACITY_HEADROOM} ({n + CAPACITY_HEADROOM})")

    # ---- load into hilrl ReplayBuffer, zero truncation, batch shapes, RAM ----
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    per_txn_bytes = None
    try:
        from hilrl.rlpd import ReplayBuffer
        # Load at capacity == n: this PROVES zero truncation (len must == n) while keeping
        # allocation to the ~4.2 GB the 21524 transitions actually need. Allocating the
        # configured 60000-cap dual-image buffer (~12 GB) is a LEARNER-BOX concern
        # (>=48 GB, DESIGN §4.7 risk #8); the full-capacity footprint is projected below.
        cap = n
        buf = ReplayBuffer.from_pt(args.demos, device=args.device, capacity=cap,
                                   storage_device="cpu", use_drq=True)
        check(len(buf) == n, f"ReplayBuffer len ({len(buf)}) == {n} (ZERO truncation at capacity {cap})")
        batch = buf.sample(8)
        check(tuple(batch["action"].shape) == (8, 7), f"sampled action shape {tuple(batch['action'].shape)} == (8,7)")
        for k in IMG_KEYS:
            check(tuple(batch["state"][k].shape) == (8, 3, 128, 128), f"sampled {k} shape (8,3,128,128)")
        # RAM footprint of loaded buffer storage tensors (states + next_states + actions).
        buf_bytes = 0
        for d in (buf.states, buf.next_states):
            for t in d.values():
                buf_bytes += t.element_size() * t.nelement()
        buf_bytes += buf.actions.element_size() * buf.actions.nelement()
        per_txn_bytes = buf_bytes / max(len(buf), 1)
        print(f"\n  offline buffer storage (cap={n}) : {buf_bytes / 1e9:.2f} GB "
              f"({per_txn_bytes / 1024:.0f} KB/transition)")
    except Exception as e:  # noqa: BLE001
        check(False, f"ReplayBuffer.from_pt load: {e}")
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"  process peak RSS (maxrss)        : {rss_after / 1e6:.2f} GB "
          f"(delta {(rss_after - rss_before) / 1e6:.2f} GB over load)")
    if per_txn_bytes and offline_cap:
        print(f"  PROJECTED offline buffer @cap={offline_cap} : "
              f"{per_txn_bytes * offline_cap / 1e9:.1f} GB (learner box; DESIGN §4.7 -> >=48 GB)")

    if meta:
        print(f"\n  step_size={meta.get('step_size')}  rot_step_size={meta.get('rot_step_size')}  "
              f"step_size_renorm={meta.get('step_size_renorm')}")

    print(f"\n=== {'ALL PASSED' if _fail == 0 else f'{_fail} CHECK(S) FAILED'} ===")
    return 1 if _fail else 0


def _read_offline_capacity(config_path: str) -> int | None:
    if not os.path.exists(config_path):
        print(f"  [WARN] config {config_path} not found; skipping capacity asserts")
        return None
    try:
        from hilrl.core.config import load_config
        cfg = load_config(config_path)
        return cfg.buffer.offline_buffer_capacity
    except Exception as e:  # noqa: BLE001
        print(f"  [WARN] could not read offline_buffer_capacity: {e}")
        return None


if __name__ == "__main__":
    raise SystemExit(main())
