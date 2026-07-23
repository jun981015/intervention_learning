"""M2 verify: BC warm-start + learner-side BC-init + mandatory critic pretrain (DESIGN §2, §8).

Vision-free (``vision_encoder_name=null`` test config) so it runs in any env with hilrl —
no resnet10 / transformers / GPU. Covers:

  * bc_warmstart on a small SYNTHETIC 7D demos.pt: MAE-based selection produces a decreasing
    open-loop MAE report + a checkpoint that loads into a fresh SAC actor (6 cont + 3 gripper);
  * learner-side BC-init: the FIRST weight blob pushed to a reconnecting actor hash-equals
    the BC weights (DESIGN §2.1);
  * critic pretrain: N actor-frozen critic updates on a synthetic offline buffer, Q-stats
    finite, and the actor HEAD is byte-unchanged (the actor-update mask, DESIGN §2.2).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch

_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import bc_warmstart as bc  # noqa: E402
from bc_fixtures import make_synthetic_demos, make_test_config  # noqa: E402

from hilrl.core.config import load_config  # noqa: E402
from hilrl.core.normalize import Normalizer  # noqa: E402
from hilrl.rlpd import ReplayBuffer  # noqa: E402
from hilrl.run.learner import (  # noqa: E402
    build_policy_and_algorithm,
    load_bc_warmstart,
    push_weights_to_queue,
    run_critic_pretrain,
)
from hilrl.transport import bytes_to_state_dict  # noqa: E402


def _fingerprint(weights: dict) -> str:
    """Order-independent hash over (key, tensor-bytes) — a robust weight-blob fingerprint."""
    h = hashlib.sha256()
    for section in sorted(weights):
        sd = weights[section]
        for k in sorted(sd):
            t = sd[k].detach().cpu().contiguous()
            h.update(section.encode())
            h.update(k.encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def _train_tiny_bc(tmp_path: Path) -> tuple[str, str]:
    demos = make_synthetic_demos(tmp_path / "demos.pt", n_episodes=5, ep_len=8, seed=1)
    config = make_test_config(tmp_path / "cfg.json")
    out = str(tmp_path / "bc.pt")
    res = bc.train_bc(
        demos_path=demos, config_path=config, out_path=out,
        steps=60, batch_size=16, eval_every=20, cont_loss="nll", device="cpu", seed=0, log_every=60,
    )
    return config, out, res


def test_bc_warmstart_mae_selection_and_report(tmp_path):
    config, out, res = _train_tiny_bc(tmp_path)
    import json

    report = json.loads(Path(out).with_suffix(".mae_report.json").read_text())
    maes = [h["mae"] for h in report["mae_history"]]
    assert len(maes) >= 2
    # selection is by MAE, not loss; the selected MAE is the minimum observed.
    assert res["best"]["mae"] == min(maes)
    assert report["meta"]["selection_criterion"].startswith("open_loop_mae")
    # BC should actually reduce open-loop MAE below the initial measurement.
    assert maes[-1] < maes[0] + 1e-6


def test_bc_checkpoint_loads_into_sac_actor(tmp_path):
    config, out, _ = _train_tiny_bc(tmp_path)
    cfg = load_config(config)
    _policy, algo = build_policy_and_algorithm(cfg)
    bcw = torch.load(out, map_location="cpu", weights_only=False)
    # 6 continuous + 3-class gripper heads must load without shape errors.
    algo.load_weights({"policy": bcw["policy"], "discrete_critic": bcw["discrete_critic"]}, device="cpu")
    gw = algo.get_weights()
    assert set(gw) == {"policy", "discrete_critic"}


def test_bc_init_first_pushed_blob_equals_bc_weights(tmp_path):
    """DESIGN §2.1: the first weight blob pushed to the actor hash-equals the BC weights."""
    config, out, _ = _train_tiny_bc(tmp_path)
    cfg = load_config(config)
    _policy, algo = build_policy_and_algorithm(cfg)

    # BC-init load path used by the learner on a fresh start.
    load_bc_warmstart(algo, out, device="cpu")

    # The actual push path the learner runs at startup.
    from queue import Queue

    q: Queue = Queue(maxsize=2)
    push_weights_to_queue(q, algo)
    pushed = bytes_to_state_dict(q.get_nowait())

    bcw = torch.load(out, map_location="cpu", weights_only=False)
    bc_weights = {"policy": bcw["policy"], "discrete_critic": bcw["discrete_critic"]}
    assert _fingerprint(pushed) == _fingerprint(bc_weights)


def test_tamed_target_entropy_flows_into_sac(tmp_path):
    """DESIGN §2.3: explicit target_entropy must reach SAC, not the None -> -dim/2 default.

    The test config sets target_entropy=-21.0; the default for 6 cont + 1 discrete would be
    -(6+1)/2 = -3.5, so -21.0 proves the explicit (tamed, exploitation-biased) value flows.
    """
    config = make_test_config(tmp_path / "cfg.json")
    cfg = load_config(config)
    assert cfg.algorithm.target_entropy == -21.0
    _policy, algo = build_policy_and_algorithm(cfg)
    assert algo.target_entropy == -21.0
    assert abs(algo.temperature - 0.01) < 1e-6  # temperature_init honored


def test_real_config_target_entropy_and_knobs():
    """The shipped configs/train_banana_ur7e.json carries the tamed temperature + M2 knobs."""
    from realhil.config import load_config as realhil_load

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "train_banana_ur7e.json"
    cfg = realhil_load(str(cfg_path))
    assert cfg.train.algorithm.target_entropy == -21.0
    assert cfg.train.algorithm.temperature_init == 0.01
    assert cfg.train.algorithm.use_backup_entropy is False
    assert cfg.critic_pretrain_steps == 5000  # M1-declared knob, M2-implemented


def test_real_config_normalizer_stats_dropped_comment(tmp_path):
    """BUG 1: build_actor's Normalizer must survive the real config's stray _comment string.

    configs/train_banana_ur7e.json carries a ``_comment_action_stats`` string inside
    ``dataset_stats``; hilrl's loader keeps it, and Normalizer would ``.items()`` it -> crash.
    ``clean_dataset_stats`` must drop it, and the Normalizer must still normalize obs.
    """
    from hilrl.core.config import load_config as hilrl_load
    from hilrl.core.normalize import Normalizer

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "train_banana_ur7e.json"
    cfg = hilrl_load(str(cfg_path))
    assert isinstance(cfg.dataset_stats.get("_comment_action_stats"), str)  # the trap

    clean = bc.clean_dataset_stats(cfg.dataset_stats)
    assert "_comment_action_stats" not in clean
    assert all(isinstance(v, dict) for v in clean.values())
    # This is exactly the call that crashed at bc_warmstart.py:87; must not raise now.
    norm = Normalizer(
        normalization_mapping=cfg.normalization_mapping, dataset_stats=clean,
        device="cpu", num_discrete_actions=cfg.policy.num_discrete_actions,
    )
    out = norm.normalize_obs({"observation.state": torch.zeros(1, 7)})
    assert out["observation.state"].shape == (1, 7)


def test_build_actor_real_config_if_transformers(tmp_path):
    """BUG 1 (full path): build_actor(real config) must succeed end-to-end where resnet10
    is available. Skipped where transformers is absent (unit envs)."""
    pytest.importorskip("transformers")
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "train_banana_ur7e.json"
    policy, normalizer, cfg = bc.build_actor(str(cfg_path))
    assert cfg.policy.output_features["action"].shape[0] == 6
    out = normalizer.normalize_obs({"observation.state": torch.zeros(1, 7)})
    assert out["observation.state"].shape == (1, 7)


def test_episode_spans_51_not_101(tmp_path):
    """BUG 2: episodes come from _meta.episode_lengths, NOT dones|truncateds.

    The synthetic fixture mirrors the real converter: done at a MID-episode success onset +
    truncated at the episode END. Naive dones|truncateds double-counts; get_episode_spans
    must return exactly n_episodes and tile the whole buffer.
    """
    n_ep, ep_len = 7, 8
    demos = make_synthetic_demos(tmp_path / "demos.pt", n_episodes=n_ep, ep_len=ep_len, seed=3)
    payload = bc.load_demos(demos)
    spans = bc.get_episode_spans(payload)

    assert len(spans) == n_ep
    assert spans[0][0] == 0 and spans[-1][1] == n_ep * ep_len
    assert all(hi - lo == ep_len for lo, hi in spans)
    # Prove the old (buggy) approach WOULD have over-counted (guards the regression).
    naive = int((payload["dones"].bool() | payload["truncateds"].bool()).sum())
    assert naive > n_ep


def test_real_demos_parses_to_51_episodes():
    """BUG 2 on the ACTUAL artifact (if present): data/demos.pt -> exactly 51 episodes."""
    demos = Path(__file__).resolve().parents[1] / "data" / "demos.pt"
    if not demos.exists():
        pytest.skip("real data/demos.pt not present")
    # mmap=True keeps the 4GB of image tensors on disk; get_episode_spans only touches the
    # small _meta dict + actions.shape, so this stays cheap.
    payload = torch.load(demos, map_location="cpu", weights_only=False, mmap=True)
    spans = bc.get_episode_spans(payload)
    assert len(spans) == 51
    assert spans[-1][1] == int(payload["actions"].shape[0]) == 21524


def test_classifier_probability_rejects_batch():
    """Suggestion: probability() is single-obs; a multi-frame batch must raise, not silently
    drop frames (which would mislabel per-step reward)."""
    from realhil.reward.classifier import CAM1_KEY, CAM2_KEY, SuccessClassifier

    ckpt = Path(__file__).resolve().parents[1] / "artifacts/hilserl/reward_classifier/checkpoint"
    if not (ckpt / "model.safetensors").exists():
        pytest.skip("rescued classifier checkpoint not present")
    clf = SuccessClassifier(str(ckpt), device="cpu")
    b2 = {CAM1_KEY: torch.rand(2, 3, 128, 128), CAM2_KEY: torch.rand(2, 3, 128, 128)}
    with pytest.raises(ValueError, match="single-obs"):
        clf.probability(b2)
    b1 = {CAM1_KEY: torch.rand(1, 3, 128, 128), CAM2_KEY: torch.rand(1, 3, 128, 128)}
    assert 0.0 <= clf.probability(b1) <= 1.0


def test_eval_policy_strict_load_rejects_mismatch(tmp_path):
    """W-c: eval_policy must refuse a key-mismatched checkpoint (else a partly-random policy
    reports a plausible-but-meaningless MAE)."""
    from safetensors.torch import save_file

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_policy

    config = make_test_config(tmp_path / "cfg.json")
    cfg = load_config(config)
    policy, _algo = build_policy_and_algorithm(cfg)

    bad = str(tmp_path / "bad.safetensors")
    save_file({"totally.wrong.key": torch.zeros(3)}, bad)
    with pytest.raises(RuntimeError, match="mismatch"):
        eval_policy.load_policy_weights(policy, bad)


def test_critic_pretrain_magnitude_gate_keeps_actor_frozen(tmp_path):
    """W-a: a finite-but-exploded Q must ABORT with the actor still frozen (BC init protected)."""
    demos = make_synthetic_demos(tmp_path / "demos.pt", n_episodes=6, ep_len=8, seed=4)
    config = make_test_config(tmp_path / "cfg.json")
    cfg = load_config(config)
    _policy, algo = build_policy_and_algorithm(cfg)
    offline = ReplayBuffer.from_pt(
        demos, device="cpu", capacity=cfg.buffer.offline_buffer_capacity, use_drq=False, storage_device="cpu",
    )
    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping,
        dataset_stats=bc.clean_dataset_stats(cfg.dataset_stats),
        device="cpu", num_discrete_actions=cfg.policy.num_discrete_actions,
    )
    # An absurdly tight bound stands in for an exploded critic: any real |Q| trips it.
    with pytest.raises(RuntimeError, match="DIVERGED"):
        run_critic_pretrain(algo, offline, normalizer, batch_size=16, num_steps=2, log_freq=1,
                            q_abs_max_bound=1e-9)
    # Actor head must still be frozen (never unlocked) so the first actor update can't fire.
    assert all(not p.requires_grad for p in algo.policy.get_optim_params()["actor"])


def test_critic_pretrain_bc_mae_recheck(tmp_path):
    """W-b: pretrain re-measures open-loop MAE on the reshaped encoder + flags regression."""
    demos = make_synthetic_demos(tmp_path / "demos.pt", n_episodes=6, ep_len=8, seed=5)
    config = make_test_config(tmp_path / "cfg.json")
    cfg = load_config(config)
    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping,
        dataset_stats=bc.clean_dataset_stats(cfg.dataset_stats),
        device="cpu", num_discrete_actions=cfg.policy.num_discrete_actions,
    )

    def _offline():
        return ReplayBuffer.from_pt(
            demos, device="cpu", capacity=cfg.buffer.offline_buffer_capacity,
            use_drq=False, storage_device="cpu",
        )

    # Normal run: stats present + finite; regression flag is a bool.
    _p, algo = build_policy_and_algorithm(cfg)
    stats = run_critic_pretrain(algo, _offline(), normalizer, batch_size=16, num_steps=8, log_freq=4)
    assert stats["ran"] is True
    for k in ("mae_before", "mae_after", "bc_drift"):
        assert stats[k] == stats[k] and stats[k] >= 0.0  # finite, non-negative
    assert isinstance(stats["bc_mae_regressed"], bool)

    # factor=0 forces the regression flag whenever the policy output moved at all.
    _p2, algo2 = build_policy_and_algorithm(cfg)
    stats2 = run_critic_pretrain(algo2, _offline(), normalizer, batch_size=16, num_steps=8,
                                 log_freq=4, mae_regression_factor=0.0)
    assert stats2["bc_mae_regressed"] is (stats2["mae_after"] > 1e-6)


def test_critic_pretrain_actor_frozen_and_q_finite(tmp_path):
    demos = make_synthetic_demos(tmp_path / "demos.pt", n_episodes=6, ep_len=8, seed=2)
    config = make_test_config(tmp_path / "cfg.json")
    cfg = load_config(config)
    _policy, algo = build_policy_and_algorithm(cfg)

    offline = ReplayBuffer.from_pt(
        demos, device="cpu", capacity=cfg.buffer.offline_buffer_capacity,
        use_drq=False, storage_device="cpu",
    )
    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping, dataset_stats=cfg.dataset_stats,
        device="cpu", num_discrete_actions=cfg.policy.num_discrete_actions,
    )

    actor_params = algo.policy.get_optim_params()["actor"]
    before_actor = [p.detach().clone() for p in actor_params]
    critic_before = [p.detach().clone() for p in algo.critic_ensemble.critics.parameters()]

    # Runs N actor-frozen critic updates; raises if Q goes non-finite; asserts head unchanged.
    run_critic_pretrain(algo, offline, normalizer, batch_size=16, num_steps=8, log_freq=4)

    # Actor head byte-unchanged (the actor-update mask).
    for b, p in zip(before_actor, actor_params):
        assert torch.equal(b, p)

    # Critic actually moved (pretrain did something).
    critic_after = list(algo.critic_ensemble.critics.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(critic_before, critic_after))

    # Q on demo (s,a) is finite.
    it = offline.get_iterator(batch_size=16, async_prefetch=False)
    raw = next(it)
    raw["state"] = normalizer.normalize_obs(raw["state"])
    raw["next_state"] = normalizer.normalize_obs(raw["next_state"])
    qs = algo.q_stats_on_demo(raw)
    assert qs["finite"]
