"""eval_policy.py — policy evaluation harness (DESIGN §8 M2/M7).

M2 (implemented): OPEN-LOOP poseMAE of a checkpoint on held-out demo episodes — the same
metric ``bc_warmstart.py`` selects by (standing lesson: select/eval by MAE, not loss). Loads
a BC warm-start checkpoint (``{"policy":..., "discrete_critic":...}``) OR a raw
GaussianActorNetwork safetensors, reconstructs the actor, and reports mean |tanh(mean) -
demo_cont| + gripper accuracy per held-out episode and overall.

M7 (deferred): closed-loop success-rate eval against the fake/real gateway.

Run::

    python scripts/eval_policy.py --config configs/train_banana_ur7e.json \
        --checkpoint outputs/bc/bc_banana.pt --demos data/demos.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling bc_warmstart
import bc_warmstart as bc  # noqa: E402


def _assert_strict_load(module, state_dict, what: str) -> None:
    """STRICT load: a key mismatch means a partly-random policy + a meaningless MAE
    (wrong go/no-go), so fail loudly instead of silently loading garbage (W-c)."""
    missing, unexpected = module.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"{what}: state_dict mismatch — refusing to eval a partly-random policy.\n"
            f"  missing:    {sorted(missing)}\n  unexpected: {sorted(unexpected)}"
        )


def load_policy_weights(policy, checkpoint: str) -> None:
    """Load actor (+ discrete critic) weights from a BC .pt or a policy safetensors (STRICT)."""
    ckpt = Path(checkpoint)
    if ckpt.is_dir():
        ckpt = ckpt / "pretrained_model" / "model.safetensors"
    if str(ckpt).endswith(".safetensors"):
        from safetensors.torch import load_file

        _assert_strict_load(policy, load_file(str(ckpt)), f"policy safetensors {ckpt}")
        return
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "policy" in blob:  # BC warm-start format (already strict)
        policy.actor.load_state_dict(blob["policy"])
        if "discrete_critic" in blob and policy.discrete_critic is not None:
            policy.discrete_critic.load_state_dict(blob["discrete_critic"])
    else:
        _assert_strict_load(policy, blob, f"raw policy blob {ckpt}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Open-loop policy MAE eval on held-out demos.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True,
                    help="BC .pt or GaussianActorNetwork safetensors / ckpt dir.")
    ap.add_argument("--demos", required=True)
    ap.add_argument("--heldout-every", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    policy, normalizer, _cfg = bc.build_actor(args.config)
    load_policy_weights(policy, args.checkpoint)
    policy.to(args.device).eval()
    normalizer.to(args.device)

    payload = bc.load_demos(args.demos)
    states, actions = payload["states"], payload["actions"].to(torch.float32)
    n = int(actions.shape[0])
    spans = bc.get_episode_spans(payload)
    _train_idx, held_idx, held_eps = bc.split_train_heldout(spans, n, args.heldout_every)
    if len(held_idx) == 0:
        held_idx = torch.arange(n)
        held_eps = list(range(len(spans)))

    overall_mae, overall_grip = bc.open_loop_mae(
        policy, normalizer, states, actions, held_idx, args.device, args.batch_size
    )
    print("\n==== OPEN-LOOP POLICY EVAL ====")
    print(f"checkpoint={args.checkpoint}")
    print(f"held-out episodes={held_eps}  frames={len(held_idx)}")
    for ei in held_eps:
        lo, hi = spans[ei]
        idx = torch.arange(lo, hi)
        mae, grip = bc.open_loop_mae(policy, normalizer, states, actions, idx, args.device, args.batch_size)
        print(f"  ep{ei:3d}: open_loop_MAE={mae:.5f}  grip_acc={grip:.3f}  (n={hi - lo})")
    print(f"OVERALL: open_loop_MAE={overall_mae:.5f}  grip_acc={overall_grip:.3f}")


if __name__ == "__main__":
    main()
