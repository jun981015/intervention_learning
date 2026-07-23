"""realhil.run.learner — GPU-side learner thin main (DESIGN §2, §4.1, §4.7).

Unlike the actor, the learner IS a thin main over ``hilrl.run.learner`` — it reuses the
hilrl trainer, buffers, mixer, gRPC LearnerService, checkpointing, and the
intervention->both-buffers routing (verified implemented in hilrl, zero changes). This
wrapper:

  1. loads ``configs/train_banana_ur7e.json`` via :mod:`realhil.config` (full §4.7 knob
     port; 7D action dims flow from the config);
  2. loads ``demos.pt`` into the OFFLINE buffer with a capacity/len guard (zero
     truncation) — reproducing the prep dry-run that idles at
     ``online_step_before_learning`` until the actor streams online steps;
  3. wires **checkpoint resume** (``--resume``): restores BOTH buffers + step count +
     policy/algorithm/optimizers, then the learner's initial weight push hands the
     restored weights to a reconnecting actor. The resume machinery lives in
     ``hilrl.run.learner.resume_training_state`` (added in mujoco_hil_rl so sim + real
     share one core).

M2 seams (declared here, IMPLEMENTED in M2 — leave the hooks/knobs):
  * ``cfg.bc_warmstart_path``   — load BC-pretrained GaussianActor weights into the
    LEARNER's actor BEFORE training (learner owns the canonical policy; §2.1).
  * ``cfg.critic_pretrain_steps`` — mandatory offline critic warm-up with the actor
    frozen before online actor updates unlock (§2.2). Both are declared in the config and
    read here but NOT acted on in M1.

Run::

    python -m realhil.run.learner --config configs/train_banana_ur7e.json \
        --demos data/demos.pt [--resume outputs/<job>/checkpoints/last]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from realhil.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="realhil learner (thin main over hilrl).")
    parser.add_argument("--config", required=True, help="Path to train_banana_ur7e.json.")
    parser.add_argument("--demos", default="data/demos.pt",
                        help="Offline demos.pt (skipped if missing; ignored on --resume).")
    parser.add_argument("--output-dir", default=None,
                        help="Checkpoints/logs dir (default: cfg.output_dir or outputs/<job_name>).")
    parser.add_argument("--resume", default=None,
                        help="Resume from a checkpoint dir / output_dir / 'last' pointer "
                             "(restores BOTH buffers + step count; skips the demos seed).")
    parser.add_argument("--bc-warmstart", default=None,
                        help="BC warm-start checkpoint (.pt); overrides cfg.bc_warmstart_path (§2.1).")
    parser.add_argument("--critic-pretrain-steps", type=int, default=None,
                        help="Actor-frozen offline critic warm-up steps; overrides "
                             "cfg.critic_pretrain_steps (§2.2).")
    parser.add_argument("--critic-pretrain-q-abs-max", type=float, default=None,
                        help="Divergence bound on demo-(s,a) |Q| during critic pretrain "
                             "(default 10/(1-discount)); exceeding it aborts, actor stays frozen.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    # Determine demo length for the capacity guard (§4.7) without loading images twice.
    demo_len = None
    if args.resume is None and Path(args.demos).exists():
        payload = torch.load(args.demos, map_location="cpu", weights_only=False)
        demo_len = int(payload["actions"].shape[0])
        del payload

    cfg = load_config(args.config, assert_demo_len=demo_len)
    train_cfg = cfg.train

    logging.info(
        f"[REALHIL-LEARNER] 7D action space; step_size={cfg.step_size} rot_step_size={cfg.rot_step_size} "
        f"v_max_policy={cfg.v_max_policy}; offline_cap={train_cfg.buffer.offline_buffer_capacity} "
        f"online_cap={train_cfg.buffer.online_buffer_capacity} discount={train_cfg.algorithm.discount}"
    )
    # M2 seams, now IMPLEMENTED (§2.1 BC-init, §2.2 critic pretrain). Both flow into the
    # shared hilrl trainer so sim + real use one code path. CLI overrides the config knob.
    bc_warmstart_path = args.bc_warmstart or cfg.bc_warmstart_path
    critic_pretrain_steps = (
        args.critic_pretrain_steps if args.critic_pretrain_steps is not None else cfg.critic_pretrain_steps
    )
    if bc_warmstart_path:
        logging.info(f"[REALHIL-LEARNER] BC warm-start (learner-side, §2.1): {bc_warmstart_path}")
    if critic_pretrain_steps:
        logging.info(
            f"[REALHIL-LEARNER] critic_pretrain_steps={critic_pretrain_steps} "
            "(actor-frozen offline critic warm-up, §2.2)"
        )
    logging.info(
        f"[REALHIL-LEARNER] target_entropy={train_cfg.algorithm.target_entropy} "
        f"temperature_init={train_cfg.algorithm.temperature_init} (tamed temperature, §2.3)"
    )

    # Import hilrl's train lazily (torch/grpc heavy); reuse it wholesale.
    from hilrl.run.learner import train

    output_dir = args.output_dir or train_cfg.output_dir or f"outputs/{train_cfg.job_name}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logging.info(f"[REALHIL-LEARNER] output_dir={output_dir}")

    train(
        train_cfg,
        demos_path=args.demos,
        output_dir=output_dir,
        resume_from=args.resume,
        bc_warmstart_path=bc_warmstart_path,
        critic_pretrain_steps=critic_pretrain_steps,
        critic_pretrain_q_abs_max=args.critic_pretrain_q_abs_max,
    )


if __name__ == "__main__":
    main()
