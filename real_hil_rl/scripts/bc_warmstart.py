"""bc_warmstart.py — B+ BC pretrain of the hilrl GaussianActor (DESIGN §2, §8 M2).

Behavior-clones the exact hilrl ``GaussianActorNetwork`` (resnet10, 128x128, 6D-continuous
head + 3-class discrete gripper head — 7D) on ``demos.pt``:

  * continuous head: NLL of the demo continuous action under the tanh-squashed Gaussian
    (``--cont-loss mse`` switches to MSE on the deterministic action ``tanh(mean)``);
  * gripper head: cross-entropy of the 3-class discrete critic logits vs the demo class.

Weight-init ONLY (RLPD has no BC loss, R02); the resulting checkpoint is loaded
LEARNER-side by ``realhil.run.learner`` before training (DESIGN §2.1). The frozen ResNet10
vision encoder stays frozen; the trainable spatial-pooling / state / head layers ARE
trained so BC shapes the shared representation the critic pretrain then reuses.

CHECKPOINT SELECTION IS BY OPEN-LOOP MAE ON HELD-OUT EPISODES, NOT BY LOSS (the standing
lesson): every ``--eval-every`` steps we measure mean |tanh(mean) - demo_cont| + gripper
accuracy on episodes held out by episode boundary, and keep the lowest-MAE checkpoint. An
MAE report is written next to the checkpoint.

Output checkpoint (torch.save): ``{"policy": actor_state_dict, "discrete_critic":
discrete_critic_state_dict, "_bc_meta": {...}}`` — exactly the shape
``SACAlgorithm.load_weights`` consumes, so ``realhil.run.learner`` loads it into the
LEARNER's actor + discrete critic with no shape surgery.

Needs hilrl (networks/config/normalize). The FULL run additionally needs the resnet10
encoder (transformers); unit tests use a ``vision_encoder_name=null`` config so they run
without it. See ``--help``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch


# --------------------------------------------------------------------------- #
# demos.pt loading + episode splitting
# --------------------------------------------------------------------------- #
def load_demos(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError(f"unsupported demos format_version {payload.get('format_version')}")
    return payload


def get_episode_spans(payload: dict) -> list[tuple[int, int]]:
    """Authoritative [lo, hi) episode spans for a demos.pt.

    Prefers ``_meta.episode_lengths`` (exactly the recorded episodes — 51 for the banana
    buffer). Falls back to ``truncateds`` (episode ENDS) only. NEVER uses ``dones``: the 7D
    converter sets ``done=True`` at the RL success ONSET (mid-episode, ~50 of them) and
    ``truncated=True`` at each episode END (51) — so ``dones | truncateds`` splits success
    episodes in two (~101), corrupting the held-out split + per-episode MAE (BUG 2).
    """
    n = int(payload["actions"].shape[0])
    meta = payload.get("_meta") or {}
    lengths = meta.get("episode_lengths")
    if lengths:
        spans, lo = [], 0
        for length in lengths:
            spans.append((lo, lo + int(length)))
            lo += int(length)
        if lo != n:
            raise ValueError(f"episode_lengths sum {lo} != n_transitions {n}")
        return spans

    # Fallback (no meta): episode ends are truncation boundaries.
    ends = payload["truncateds"].bool().nonzero(as_tuple=True)[0].tolist()
    spans, lo = [], 0
    for e in ends:
        spans.append((lo, e + 1))
        lo = e + 1
    if lo < n:  # trailing episode with no terminal flag
        spans.append((lo, n))
    return spans


def clean_dataset_stats(dataset_stats: dict | None) -> dict:
    """Keep only real per-key stat dicts for the Normalizer.

    hilrl's JSON loader retains ``_comment_*`` keys inside the ``dataset_stats`` dict as
    plain strings (they are only dropped at the dataclass level), and ``Normalizer`` calls
    ``.items()`` on every value → an ``AttributeError`` on the string (BUG 1). Drop any
    non-dict / ``_``-prefixed entries.
    """
    return {
        k: v
        for k, v in (dataset_stats or {}).items()
        if isinstance(v, dict) and not k.startswith("_")
    }


def split_train_heldout(
    spans: list[tuple[int, int]], n: int, heldout_every: int = 5, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Hold out every ``heldout_every``-th episode; return (train_idx, heldout_idx, held_eps)."""
    held_eps = list(range(0, len(spans), heldout_every)) if len(spans) > 1 else []
    held_mask = torch.zeros(n, dtype=torch.bool)
    for ei in held_eps:
        lo, hi = spans[ei]
        held_mask[lo:hi] = True
    all_idx = torch.arange(n)
    return all_idx[~held_mask], all_idx[held_mask], held_eps


# --------------------------------------------------------------------------- #
# policy construction + actor distribution
# --------------------------------------------------------------------------- #
def build_actor(config_path: str | Path):
    """Build a GaussianActorNetwork + a Normalizer from a train config JSON."""
    from hilrl.core.config import load_config
    from hilrl.core.normalize import Normalizer
    from hilrl.rlpd.networks import GaussianActorNetwork

    cfg = load_config(str(config_path))
    policy = GaussianActorNetwork(cfg.policy)
    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping,
        dataset_stats=clean_dataset_stats(cfg.dataset_stats),
        device=cfg.policy.device,
        num_discrete_actions=cfg.policy.num_discrete_actions,
    )
    return policy, normalizer, cfg


def actor_dist(actor, obs: dict, feat: dict | None):
    """Replicate Policy.forward WITHOUT the shared-encoder detach so BC trains the encoder.

    Returns (means, std, dist) where ``dist`` is the tanh-squashed diagonal Gaussian.
    """
    from hilrl.rlpd.networks import TanhMultivariateNormalDiag

    obs_enc = actor.encoder(obs, cache=feat, detach=False)
    net_out = actor.network(obs_enc)
    means = actor.mean_layer(net_out)
    log_std = actor.std_layer(net_out)
    std = torch.clamp(torch.exp(log_std), actor.std_min, actor.std_max)
    dist = TanhMultivariateNormalDiag(loc=means, scale_diag=std)
    return means, std, dist


# --------------------------------------------------------------------------- #
# batching helpers (images stored uint8 [0,255] on disk -> float[0,1] here)
# --------------------------------------------------------------------------- #
def _image_keys(states: dict) -> list[str]:
    return [k for k in states if k.startswith("observation.image")]


def make_obs(states: dict, idx: torch.Tensor, device: str) -> dict:
    obs = {}
    for k, v in states.items():
        x = v[idx].to(device)
        if k.startswith("observation.image"):
            x = x.to(torch.float32) / 255.0  # uint8 [0,255] -> float [0,1]
        else:
            x = x.to(torch.float32)
        obs[k] = x
    return obs


def cached_features(policy, obs_norm: dict):
    """Run the (frozen) resnet once under no_grad; downstream trainable layers keep grad."""
    enc = policy.encoder_actor
    if not (enc.has_images and getattr(policy, "shared_encoder", False)):
        return None
    with torch.no_grad():
        return enc.get_cached_image_features(obs_norm)


# --------------------------------------------------------------------------- #
# losses + open-loop MAE
# --------------------------------------------------------------------------- #
def bc_step_loss(policy, normalizer, obs, actions, cont_loss: str):
    """Continuous NLL/MSE + gripper CE. Returns (loss, logs)."""
    obs_norm = normalizer.normalize_obs(obs)
    feat = cached_features(policy, obs_norm)

    cont_target = actions[:, :-1]           # 6 continuous dims
    grip_target = actions[:, -1].round().long().clamp(0, 2)

    means, _std, dist = actor_dist(policy.actor, obs_norm, feat)
    if cont_loss == "nll":
        clamped = cont_target.clamp(-1 + 1e-6, 1 - 1e-6)
        loss_cont = -dist.log_prob(clamped).mean()
    else:
        loss_cont = torch.nn.functional.mse_loss(torch.tanh(means), cont_target)

    dc_logits = policy.discrete_critic(obs_norm, feat)  # (B,3)
    loss_grip = torch.nn.functional.cross_entropy(dc_logits, grip_target)

    loss = loss_cont + loss_grip
    return loss, {"loss": loss.item(), "loss_cont": loss_cont.item(), "loss_grip": loss_grip.item()}


@torch.no_grad()
def open_loop_mae(policy, normalizer, states, actions, idx, device, batch_size=256):
    """Deterministic open-loop poseMAE + gripper accuracy on the given indices."""
    policy.eval()
    tot_abs, tot_n, grip_correct = 0.0, 0, 0
    for s in range(0, len(idx), batch_size):
        b = idx[s : s + batch_size]
        obs = normalizer.normalize_obs(make_obs(states, b, device))
        feat = cached_features(policy, obs)
        means, _std, _dist = actor_dist(policy.actor, obs, feat)
        pred_cont = torch.tanh(means)
        cont_target = actions[b, :-1].to(device)
        tot_abs += (pred_cont - cont_target).abs().sum().item()
        tot_n += cont_target.numel()
        dc_logits = policy.discrete_critic(obs, feat)
        pred_grip = dc_logits.argmax(dim=-1)
        grip_target = actions[b, -1].round().long().clamp(0, 2).to(device)
        grip_correct += int((pred_grip == grip_target).sum().item())
    policy.train()
    return tot_abs / max(1, tot_n), grip_correct / max(1, len(idx))


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_bc(
    demos_path: str,
    config_path: str,
    out_path: str,
    steps: int = 5000,
    batch_size: int = 256,
    lr: float = 3e-4,
    cont_loss: str = "nll",
    heldout_every: int = 5,
    eval_every: int = 250,
    device: str = "cpu",
    seed: int = 0,
    log_every: int = 100,
) -> dict:
    torch.manual_seed(seed)
    payload = load_demos(demos_path)
    states = payload["states"]
    actions = payload["actions"].to(torch.float32)
    n = int(actions.shape[0])
    spans = get_episode_spans(payload)
    train_idx, held_idx, held_eps = split_train_heldout(spans, n, heldout_every, seed)
    if len(held_idx) == 0:  # single-episode demos: eval on the training set
        held_idx = train_idx
    logging.info(
        f"[BC] demos n={n} episodes={len(spans)} train_frames={len(train_idx)} "
        f"heldout_frames={len(held_idx)} heldout_episodes={held_eps} imgs={_image_keys(states)}"
    )

    policy, normalizer, cfg = build_actor(config_path)
    policy.to(device).train()
    normalizer.to(device)

    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=lr)

    best = {"mae": float("inf"), "step": -1, "grip_acc": 0.0}
    best_weights = None
    mae_history = []

    for step in range(1, steps + 1):
        b = train_idx[torch.randint(0, len(train_idx), (batch_size,))]
        obs = make_obs(states, b, device)
        loss, logs = bc_step_loss(policy, normalizer, obs, actions[b].to(device), cont_loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 10.0)
        opt.step()

        if step % log_every == 0:
            logging.info(f"[BC] step={step} loss={logs['loss']:.4f} "
                         f"cont={logs['loss_cont']:.4f} grip={logs['loss_grip']:.4f}")

        if step % eval_every == 0 or step == steps:
            mae, grip_acc = open_loop_mae(policy, normalizer, states, actions, held_idx, device, batch_size)
            mae_history.append({"step": step, "mae": mae, "grip_acc": grip_acc})
            logging.info(f"[BC] EVAL step={step} open_loop_MAE={mae:.5f} grip_acc={grip_acc:.4f} "
                         f"(best MAE={best['mae']:.5f} @ step {best['step']})")
            if mae < best["mae"]:
                best = {"mae": mae, "step": step, "grip_acc": grip_acc}
                best_weights = {
                    "policy": {k: v.detach().cpu().clone() for k, v in policy.actor.state_dict().items()},
                    "discrete_critic": {
                        k: v.detach().cpu().clone() for k, v in policy.discrete_critic.state_dict().items()
                    },
                }

    if best_weights is None:  # steps < eval_every: snapshot final
        best_weights = {
            "policy": {k: v.detach().cpu().clone() for k, v in policy.actor.state_dict().items()},
            "discrete_critic": {
                k: v.detach().cpu().clone() for k, v in policy.discrete_critic.state_dict().items()
            },
        }

    meta = {
        "selected_step": best["step"],
        "selected_open_loop_mae": best["mae"],
        "selected_grip_acc": best["grip_acc"],
        "cont_loss": cont_loss,
        "steps": steps,
        "heldout_episodes": held_eps,
        "config": str(config_path),
        "demos": str(demos_path),
        "selection_criterion": "open_loop_mae (NOT loss)",
    }
    payload_out = {**best_weights, "_bc_meta": meta}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload_out, out)

    report = {"meta": meta, "mae_history": mae_history}
    (out.with_suffix(".mae_report.json")).write_text(json.dumps(report, indent=2))
    logging.info(f"[BC] wrote checkpoint {out} (selected by MAE={best['mae']:.5f} @ step {best['step']})")
    logging.info(f"[BC] wrote MAE report {out.with_suffix('.mae_report.json')}")
    return {"out": str(out), "best": best, "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description="BC warm-start of the hilrl GaussianActor.")
    ap.add_argument("--demos", required=True, help="demos.pt (7D).")
    ap.add_argument("--config", required=True, help="Train config JSON (policy + normalization).")
    ap.add_argument("--out", required=True, help="Output BC checkpoint (.pt).")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cont-loss", choices=["nll", "mse"], default="nll")
    ap.add_argument("--heldout-every", type=int, default=5, help="Hold out every k-th episode.")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    train_bc(
        demos_path=args.demos, config_path=args.config, out_path=args.out,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr, cont_loss=args.cont_loss,
        heldout_every=args.heldout_every, eval_every=args.eval_every, device=args.device, seed=args.seed,
    )


if __name__ == "__main__":
    main()
