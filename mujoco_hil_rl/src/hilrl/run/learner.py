"""Learner entry point — distributed HIL-RL training server.

Ported from lerobot ``rl/learner.py``, with the lerobot config / dataset / wandb
machinery replaced by this repo's modules:

  - ``core.config.load_config`` instead of draccus;
  - ``rlpd.GaussianActorNetwork`` + ``rlpd.SACAlgorithm`` instead of make_policy/make_algorithm;
  - ``rlpd.ReplayBuffer`` (online) + ``ReplayBuffer.from_pt`` (offline demos) instead of LeRobotDataset;
  - ``rlpd.OnlineOfflineMixer`` + ``rlpd.RLTrainer`` (with ``core.Normalizer``);
  - ``rlpd.checkpoint`` (atomic split-layout) instead of lerobot save_checkpoint;
  - ``transport.LearnerService`` gRPC server.

Three-node deployment: the gRPC server binds ``cfg.actor_learner.{learner_host,
learner_port}`` — set ``learner_host`` to ``0.0.0.0`` (and a reachable port) to
accept actors from another machine. Nothing is hardcoded to localhost.

The HIL-SERL core mechanic lives in :func:`process_transitions`: every received
intervention transition is added to BOTH the online buffer AND the offline buffer,
so the offline buffer grows from human corrections even when training starts with
no demos.pt.

Run (from repo root)::

    python -m hilrl.run.learner --config configs/gym_hil_sac.json
    # optional: --demos data/demos.pt   (offline demo seed; absent => start empty)
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Full, Queue

import grpc
import torch

from hilrl.core.config import TrainConfig, load_config
from hilrl.core.constants import ACTION, DISCRETE_DIMENSION_INDEX, INFO_IS_INTERVENTION
from hilrl.core.normalize import Normalizer
from hilrl.rlpd import (
    OnlineOfflineMixer,
    ReplayBuffer,
    RLTrainer,
    SACAlgorithm,
    check_nan_in_transition,
    load_buffer,
    load_checkpoint,
    save_buffer,
    save_checkpoint,
    update_last_checkpoint,
)
from hilrl.rlpd.checkpoint import TRAINING_STATE_DIR, TRAINING_STEP_FILE
from hilrl.rlpd.networks import GaussianActorNetwork
from hilrl.rlpd.trainer import _PreprocessedIterator
from hilrl.transport import (
    MAX_MESSAGE_SIZE,
    LearnerService,
    bytes_to_python_object,
    bytes_to_transitions,
    services_pb2_grpc,
    state_to_bytes,
)
from hilrl.transport.service import MAX_WORKERS, SHUTDOWN_TIMEOUT


# --------------------------------------------------------------------------- #
# Construction helpers
# --------------------------------------------------------------------------- #
def build_policy_and_algorithm(cfg: TrainConfig) -> tuple[GaussianActorNetwork, SACAlgorithm]:
    """Construct the Gaussian actor + SAC algorithm and build optimizers."""
    policy = GaussianActorNetwork(cfg.policy)
    algorithm = SACAlgorithm(policy, cfg.algorithm)
    algorithm.make_optimizers_and_scheduler()
    return policy, algorithm


def build_buffers(
    cfg: TrainConfig,
    device: str,
    storage_device: str,
    demos_path: str | None,
) -> tuple[ReplayBuffer, ReplayBuffer | None]:
    """Build the online buffer (empty) and the offline buffer (from demos if present).

    The offline buffer starts as an EMPTY buffer (lazy-initialized on first add)
    when no demos.pt is found, so human-intervention transitions can still seed it
    at runtime (the empty-offline-buffer fallback in the mixer keeps sampling
    online-only until then).
    """
    state_keys = list(cfg.policy.input_features.keys())

    online_buffer = ReplayBuffer(
        capacity=cfg.buffer.online_buffer_capacity,
        device=device,
        state_keys=state_keys,
        use_drq=cfg.buffer.use_drq,
        storage_device=storage_device,
        optimize_memory=False,
    )

    offline_buffer: ReplayBuffer | None = None
    if demos_path is not None and Path(demos_path).exists():
        logging.info(f"[LEARNER] Loading offline demos from {demos_path}")
        _validate_demos_state_keys(demos_path, cfg.policy.input_features)
        offline_buffer = ReplayBuffer.from_pt(
            demos_path,
            device=device,
            capacity=cfg.buffer.offline_buffer_capacity,
            use_drq=cfg.buffer.use_drq,
            storage_device=storage_device,
            optimize_memory=False,
        )
        logging.info(f"[LEARNER] Offline buffer seeded with {len(offline_buffer)} demo transitions")
    else:
        # No demos: start with an empty offline buffer that runtime interventions fill.
        logging.info("[LEARNER] No demos.pt provided; offline buffer starts empty (HIL-only).")
        offline_buffer = ReplayBuffer(
            capacity=cfg.buffer.offline_buffer_capacity,
            device=device,
            state_keys=state_keys,
            use_drq=cfg.buffer.use_drq,
            storage_device=storage_device,
            optimize_memory=False,
        )

    return online_buffer, offline_buffer


def _validate_demos_state_keys(demos_path: str, input_features: dict) -> None:
    """Validate that demos.pt's state keys exactly match cfg.policy.input_features.

    A mismatch (e.g. a demo recorded with a different camera set) silently produces
    a buffer the policy can't sample from, so fail loudly listing both sets.
    """
    payload = torch.load(demos_path, map_location="cpu", weights_only=False)
    file_keys = set((payload.get("states") or {}).keys())
    expected_keys = set(input_features)
    if file_keys != expected_keys:
        raise ValueError(
            f"demos.pt state keys do not match cfg.policy.input_features.\n"
            f"  demos.pt keys:        {sorted(file_keys)}\n"
            f"  input_features keys:  {sorted(expected_keys)}"
        )


# Cap the weight-push queue: each blob is tens of MB, and if no actor is
# consuming, an unbounded queue leaks memory on every push. Keep only the
# freshest couple of blobs (drop-oldest-before-put below).
_PARAMETERS_QUEUE_MAXSIZE = 2


def push_weights_to_queue(parameters_queue: Queue, algorithm: SACAlgorithm) -> None:
    """Serialize the current actor weights and put them on the parameter queue.

    The queue is bounded; if it is full (no actor consuming) we drop the oldest
    blob before putting the new one so memory stays bounded.
    """
    state_dicts = algorithm.get_weights()
    blob = state_to_bytes(state_dicts)
    try:
        parameters_queue.put_nowait(blob)
        return
    except Full:
        pass
    try:
        parameters_queue.get_nowait()  # drop oldest
    except Empty:
        pass
    logging.warning("[LEARNER] parameters_queue full; dropped oldest weight blob")
    try:
        parameters_queue.put_nowait(blob)
    except Full:
        pass


# --------------------------------------------------------------------------- #
# gRPC server thread
# --------------------------------------------------------------------------- #
def start_grpc_server(
    cfg: TrainConfig,
    shutdown_event: threading.Event,
    parameters_queue: Queue,
    transition_queue: Queue,
    interaction_message_queue: Queue,
) -> "grpc.Server":
    """Start the LearnerService gRPC server (non-blocking) and return it."""
    service = LearnerService(
        shutdown_event=shutdown_event,
        parameters_queue=parameters_queue,
        seconds_between_pushes=0.0,  # push cadence is gated by the training loop, not here
        transition_queue=transition_queue,
        interaction_message_queue=interaction_message_queue,
        queue_get_timeout=cfg.actor_learner.queue_get_timeout,
    )

    server = grpc.server(
        ThreadPoolExecutor(max_workers=MAX_WORKERS),
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
            ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
        ],
    )
    services_pb2_grpc.add_LearnerServiceServicer_to_server(service, server)

    host = cfg.actor_learner.learner_host
    port = cfg.actor_learner.learner_port
    if server.add_insecure_port(f"{host}:{port}") == 0:
        raise RuntimeError(f"cannot bind {host}:{port}")
    server.start()
    logging.info(f"[LEARNER] gRPC server listening on {host}:{port}")
    return server


# --------------------------------------------------------------------------- #
# Ingestion + training
# --------------------------------------------------------------------------- #
def process_transitions(
    transition_queue: Queue,
    online_buffer: ReplayBuffer,
    offline_buffer: ReplayBuffer | None,
    shutdown_event: threading.Event,
) -> None:
    """Drain the transition queue into the buffers (HIL-SERL routing).

    Each NaN-free transition is added to the online buffer. Intervention
    transitions are ALSO added to the offline buffer (the core HIL-SERL mechanic),
    which is why the offline buffer fills up even with no demos.pt.
    """
    while not transition_queue.empty() and not shutdown_event.is_set():
        payload = transition_queue.get()
        transitions = bytes_to_transitions(payload)

        for transition in transitions:
            if check_nan_in_transition(
                observations=transition["state"],
                actions=transition[ACTION],
                next_state=transition["next_state"],
            ):
                logging.warning("[LEARNER] NaN detected in transition, skipping")
                continue

            online_buffer.add(**transition)

            comp = transition.get("complementary_info") or {}
            if offline_buffer is not None and _is_intervention(comp):
                offline_buffer.add(**transition)


def _resolve_checkpoint_dir(resume_from: str | Path) -> Path:
    """Resolve ``resume_from`` to a concrete checkpoint dir.

    Accepts a numbered checkpoint dir directly, or a dir containing a ``last`` pointer
    (symlink or ``last.json`` fallback), or an ``output_dir`` whose ``checkpoints/last``
    is followed. Raises if nothing resumable is found.
    """
    p = Path(resume_from)
    candidates = [p, p / "last", p / "checkpoints" / "last"]
    for c in candidates:
        if (c / TRAINING_STATE_DIR / TRAINING_STEP_FILE).exists():
            return c
        # ``last`` may be a symlink or a *.json text pointer (no-symlink filesystems).
        js = c.with_suffix(".json")
        if c.is_symlink():
            return c.resolve()
        if js.exists():
            return Path(json.loads(js.read_text())["checkpoint"])
    raise FileNotFoundError(f"no resumable checkpoint under {resume_from} (tried {candidates})")


def _empty_buffer(cfg: TrainConfig, device: str, storage_device: str) -> ReplayBuffer:
    return ReplayBuffer(
        capacity=cfg.buffer.offline_buffer_capacity,
        device=device,
        state_keys=list(cfg.policy.input_features.keys()),
        use_drq=cfg.buffer.use_drq,
        storage_device=storage_device,
        optimize_memory=False,
    )


def resume_training_state(
    resume_from: str | Path,
    cfg: TrainConfig,
    device: str,
    storage_device: str,
    policy: GaussianActorNetwork,
    algorithm: SACAlgorithm,
) -> tuple[ReplayBuffer, ReplayBuffer, int, int]:
    """Restore a full learner state from a checkpoint (the M1 resume contract).

    Restores, in place, the policy + algorithm (critic targets, log_alpha) + optimizers,
    and returns freshly-loaded online & offline buffers plus the optimization/interaction
    step counters. The caller then does its normal initial weight push, so a reconnecting
    actor receives the RESTORED weights (not a fresh random init).
    """
    ckpt = _resolve_checkpoint_dir(resume_from)
    logging.info(f"[LEARNER] Resuming from checkpoint {ckpt}")
    ts = load_checkpoint(
        ckpt,
        policy=policy,
        algorithm=algorithm,
        optimizers=algorithm.get_optimizers(),
        device=device,
    )
    common = dict(
        device=device,
        storage_device=storage_device,
        use_drq=cfg.buffer.use_drq,
        optimize_memory=False,
    )
    online = load_buffer(ckpt, "online", capacity=cfg.buffer.online_buffer_capacity, **common)
    offline = load_buffer(ckpt, "offline", capacity=cfg.buffer.offline_buffer_capacity, **common)
    if online is None:
        online = ReplayBuffer(
            capacity=cfg.buffer.online_buffer_capacity,
            device=device,
            state_keys=list(cfg.policy.input_features.keys()),
            use_drq=cfg.buffer.use_drq,
            storage_device=storage_device,
            optimize_memory=False,
        )
    if offline is None:
        offline = _empty_buffer(cfg, device, storage_device)
    logging.info(
        f"[LEARNER] Resumed: step={ts['step']} interaction_step={ts['interaction_step']} "
        f"online_buffer={len(online)} offline_buffer={len(offline)}"
    )
    return online, offline, int(ts["step"]), int(ts["interaction_step"])


def _is_intervention(comp: dict) -> bool:
    """Read the intervention flag from complementary_info (tensor / scalar / bool)."""
    val = comp.get(INFO_IS_INTERVENTION, comp.get("is_intervention", False))
    if isinstance(val, torch.Tensor):
        return bool(val.any().item())
    return bool(val)


def process_interactions(
    interaction_message_queue: Queue, shutdown_event: threading.Event
) -> dict | None:
    """Drain interaction (episode-stat) messages; return the most recent."""
    last_message = None
    while not interaction_message_queue.empty() and not shutdown_event.is_set():
        last_message = bytes_to_python_object(interaction_message_queue.get())
    return last_message


def load_bc_warmstart(algorithm: SACAlgorithm, bc_warmstart_path: str, device: str) -> None:
    """Load BC-pretrained actor + discrete-critic weights into the LEARNER's policy (§2.1).

    The learner owns the canonical policy; loading BC weights here (before training + before
    the initial weight push) is what makes the actor start from the BC init rather than a
    random one. The BC checkpoint is a ``{"policy": actor_sd, "discrete_critic": dc_sd, ...}``
    dict — exactly the shape ``SACAlgorithm.load_weights`` consumes (produced by
    ``real_hil_rl/scripts/bc_warmstart.py``).
    """
    logging.info(f"[LEARNER] Loading BC warm-start weights from {bc_warmstart_path}")
    bc = torch.load(bc_warmstart_path, map_location="cpu", weights_only=False)
    weights = {"policy": bc["policy"]}
    if "discrete_critic" in bc:
        weights["discrete_critic"] = bc["discrete_critic"]
    algorithm.load_weights(weights, device=device)
    logging.info("[LEARNER] BC warm-start loaded into learner actor + discrete critic")


@torch.no_grad()
def _policy_det_continuous_action(algorithm: SACAlgorithm, obs: dict) -> torch.Tensor:
    """Deterministic (mode) continuous action tanh(mean) for a normalized obs dict.

    Mirrors what the actor emits at eval, so it can measure whether the policy's OUTPUT
    drifts during critic pretrain even when the actor-HEAD params are byte-unchanged
    (the shared SLE/projection is reshaped by the critic — W-b).
    """
    policy = algorithm.policy
    actor = policy.actor
    enc = policy.encoder_actor
    feat = None
    if enc.has_images and getattr(policy, "shared_encoder", False):
        feat = enc.get_cached_image_features(obs)
    obs_enc = actor.encoder(obs, cache=feat, detach=False)
    means = actor.mean_layer(actor.network(obs_enc))
    return torch.tanh(means)


def run_critic_pretrain(
    algorithm: SACAlgorithm,
    offline_buffer: ReplayBuffer,
    normalizer: Normalizer,
    batch_size: int,
    num_steps: int,
    log_freq: int = 100,
    q_abs_max_bound: float | None = None,
    mae_regression_factor: float = 2.0,
) -> dict:
    """MANDATORY offline critic warm-up with the actor frozen (DESIGN §2.2).

    Runs ``num_steps`` critic-only RLPD updates sampled from the OFFLINE buffer before any
    online actor update. The actor head is frozen (``freeze_actor_head``); the shared
    encoder + critics warm up. Gates before unlocking actor updates:

      * (W-a) demo-(s,a) Q must be FINITE **and bounded** — a critic that explodes to a
        finite-but-huge value (Q~1e8, a common RLPD-on-offline failure) would otherwise pass
        and the first actor update destroys the BC init. Aborts (raises, actor stays frozen)
        if ``q_abs_max`` exceeds ``q_abs_max_bound`` (default ``10 / (1-discount)`` — 10x the
        max attainable return) or if Q explodes by orders of magnitude vs the first reading.
      * (W-b) BC-drift re-check: the BC checkpoint MAE was measured on the PRE-pretrain
        encoder; pretrain reshapes the shared projection, so the policy output for a fixed
        obs can drift though the head is pinned. Re-measures open-loop MAE (vs demo actions)
        and the before/after policy-output drift on a fixed offline batch, logs both, and
        WARNS if MAE regressed materially (``> mae_regression_factor x`` the pre-pretrain MAE).

    Asserts the actor head is byte-unchanged afterwards. Returns a stats dict.
    """
    if num_steps <= 0:
        return {"ran": False, "reason": "num_steps<=0"}
    if offline_buffer is None or len(offline_buffer) == 0:
        logging.warning("[LEARNER] critic_pretrain_steps set but offline buffer empty; skipping.")
        return {"ran": False, "reason": "empty_offline"}
    if len(offline_buffer) < batch_size:
        logging.warning(
            f"[LEARNER] offline buffer ({len(offline_buffer)}) < batch_size ({batch_size}); "
            "skipping critic pretrain."
        )
        return {"ran": False, "reason": "buffer<batch"}

    if q_abs_max_bound is None:
        q_abs_max_bound = 10.0 / max(1e-6, 1.0 - algorithm.config.discount)

    logging.info(
        f"[LEARNER] Critic pretrain: {num_steps} actor-frozen critic updates on offline buffer "
        f"(q_abs_max_bound={q_abs_max_bound:.1f})"
    )
    algorithm.freeze_actor_head(True)
    actor_params = algorithm.policy.get_optim_params()["actor"]
    before = [p.detach().clone() for p in actor_params]

    # Fixed eval batch (normalized once) for the W-b BC-drift / MAE re-check.
    eval_raw = offline_buffer.sample(batch_size)
    eval_obs = normalizer.normalize_obs(eval_raw["state"])
    eval_actions = eval_raw[ACTION]
    demo_cont = (
        eval_actions[:, :DISCRETE_DIMENSION_INDEX]
        if algorithm.policy_config.num_discrete_actions is not None
        else eval_actions
    )
    a_before = _policy_det_continuous_action(algorithm, eval_obs)
    mae_before = (a_before - demo_cont).abs().mean().item()

    raw = offline_buffer.get_iterator(batch_size=batch_size, async_prefetch=False, queue_size=2)
    it = _PreprocessedIterator(raw, normalizer)

    q_first = None
    q_last = None
    for step in range(1, num_steps + 1):
        algorithm.critic_pretrain_step(next(it))
        if step % log_freq == 0 or step == num_steps:
            qs = algorithm.q_stats_on_demo(next(it))
            if not qs["finite"]:
                raise RuntimeError(
                    f"[LEARNER] critic pretrain DIVERGED (non-finite Q) at step {step}: {qs}"
                )
            # (W-a) magnitude gate: finite-but-exploded Q is still divergence.
            if qs["q_abs_max"] > q_abs_max_bound:
                raise RuntimeError(
                    f"[LEARNER] critic pretrain DIVERGED (|Q|={qs['q_abs_max']:.3e} > bound "
                    f"{q_abs_max_bound:.3e}) at step {step}; actor stays frozen (BC init protected)."
                )
            if q_first is None:
                q_first = qs["q_mean"]
            elif abs(qs["q_mean"]) > 1e3 * (abs(q_first) + 1.0):
                raise RuntimeError(
                    f"[LEARNER] critic pretrain DIVERGED (Q exploded {q_first:.3e} -> "
                    f"{qs['q_mean']:.3e}) at step {step}; actor stays frozen."
                )
            q_last = qs["q_mean"]
            logging.info(
                f"[LEARNER] critic_pretrain step={step}/{num_steps} "
                f"q_mean={qs['q_mean']:.4f} q_min={qs['q_min']:.4f} q_max={qs['q_max']:.4f} "
                f"q_abs_max={qs['q_abs_max']:.4f}"
            )

    # (W-b) Re-check policy output on the representation that actually enters online RL.
    a_after = _policy_det_continuous_action(algorithm, eval_obs)
    mae_after = (a_after - demo_cont).abs().mean().item()
    bc_drift = (a_after - a_before).abs().mean().item()
    regressed = mae_after > mae_before * mae_regression_factor + 1e-6

    algorithm.freeze_actor_head(False)

    # Actor-update mask verification: the actor HEAD must be byte-identical afterwards.
    max_delta = max((p - b).abs().max().item() for b, p in zip(before, actor_params)) if before else 0.0
    if max_delta != 0.0:
        raise RuntimeError(f"[LEARNER] actor head changed during critic pretrain (max_delta={max_delta})")
    rose = q_last is not None and q_first is not None and q_last >= q_first
    trend = "positive-trending" if rose else "flat/negative"
    logging.info(
        f"[LEARNER] Critic pretrain done: actor head unchanged (max_delta=0); "
        f"demo Q {q_first} -> {q_last} ({trend}); "
        f"BC open-loop MAE {mae_before:.5f} -> {mae_after:.5f} (policy-output drift={bc_drift:.5f})."
    )
    if regressed:
        logging.warning(
            f"[LEARNER] BC MAE REGRESSED during critic pretrain: {mae_before:.5f} -> {mae_after:.5f} "
            f"(> {mae_regression_factor}x). The shared encoder reshaping moved the policy away from "
            "the BC init; consider fewer critic_pretrain_steps or a lower critic_lr."
        )
    logging.info("[LEARNER] actor updates UNLOCKED.")
    return {
        "ran": True,
        "q_first": q_first,
        "q_last": q_last,
        "q_abs_max_bound": q_abs_max_bound,
        "mae_before": mae_before,
        "mae_after": mae_after,
        "bc_drift": bc_drift,
        "bc_mae_regressed": regressed,
        "actor_head_max_delta": max_delta,
    }


def train(
    cfg: TrainConfig,
    demos_path: str | None,
    output_dir: str,
    resume_from: str | None = None,
    bc_warmstart_path: str | None = None,
    critic_pretrain_steps: int = 0,
    critic_pretrain_q_abs_max: float | None = None,
) -> None:
    """Main learner loop: ingest actor transitions, run SAC, push weights, checkpoint.

    ``resume_from`` (M1): a checkpoint dir / output_dir / ``last`` pointer to restore
    BOTH buffers + policy/algorithm/optimizers + step counters from, instead of seeding
    the offline buffer from ``demos_path``. The subsequent initial weight push then hands
    the restored weights to any reconnecting actor.

    ``bc_warmstart_path`` (M2, DESIGN §2.1): load BC-pretrained actor + discrete-critic
    weights into the LEARNER before training. Applied only on a fresh start (never on
    ``resume_from``, which restores already-trained weights). The initial weight push then
    hands the BC init to the actor — the first pushed blob hash-equals the BC weights.

    ``critic_pretrain_steps`` (M2, DESIGN §2.2): MANDATORY offline critic warm-up. After the
    initial (BC) push, run this many actor-frozen critic-only updates on the offline buffer
    before entering the online loop where actor updates unlock.
    """
    device = cfg.policy.device
    storage_device = cfg.buffer.storage_device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("[LEARNER] CUDA requested but unavailable; falling back to CPU.")
        device = "cpu"
        cfg.policy.device = "cpu"

    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    wandb_logger = _maybe_make_wandb(cfg)

    logging.info("[LEARNER] Building policy + SAC algorithm")
    policy, algorithm = build_policy_and_algorithm(cfg)
    policy.train()

    if resume_from is not None:
        online_buffer, offline_buffer, resume_step, resume_interaction = resume_training_state(
            resume_from, cfg, device, storage_device, policy, algorithm
        )
    else:
        online_buffer, offline_buffer = build_buffers(cfg, device, storage_device, demos_path)
        resume_step, resume_interaction = 0, 0
        # BC-init (§2.1): load BC weights into the learner BEFORE the initial weight push,
        # so the first pushed blob == BC weights. Skipped on resume (weights restored).
        if bc_warmstart_path:
            load_bc_warmstart(algorithm, bc_warmstart_path, device)

    data_mixer = OnlineOfflineMixer(
        online_buffer=online_buffer,
        offline_buffer=offline_buffer,
        online_ratio=cfg.buffer.online_ratio,
    )

    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping,
        dataset_stats=cfg.dataset_stats,
        device=device,
        num_discrete_actions=cfg.policy.num_discrete_actions,
    )

    trainer = RLTrainer(
        algorithm=algorithm,
        data_mixer=data_mixer,
        batch_size=cfg.batch_size,
        normalizer=normalizer,
        async_prefetch=cfg.buffer.async_prefetch,
    )

    # gRPC plumbing.
    shutdown_event = threading.Event()
    parameters_queue: Queue = Queue(maxsize=_PARAMETERS_QUEUE_MAXSIZE)
    transition_queue: Queue = Queue()
    interaction_message_queue: Queue = Queue()

    # Push initial weights so the actor starts with a valid policy. With BC-init loaded
    # above, this FIRST pushed blob hash-equals the BC weights (DESIGN §2.1 verify).
    push_weights_to_queue(parameters_queue, algorithm)

    server = start_grpc_server(
        cfg, shutdown_event, parameters_queue, transition_queue, interaction_message_queue
    )

    # MANDATORY offline critic warm-up (§2.2), after the initial BC push, before the online
    # loop unlocks actor updates. Skipped on resume (critic already trained).
    if resume_from is None and critic_pretrain_steps > 0:
        run_critic_pretrain(
            algorithm, offline_buffer, normalizer, cfg.batch_size, critic_pretrain_steps,
            log_freq=max(1, critic_pretrain_steps // 10),
            q_abs_max_bound=critic_pretrain_q_abs_max,
        )

    online_step_before_learning = cfg.buffer.online_step_before_learning
    push_freq = cfg.actor_learner.policy_parameters_push_frequency
    save_freq = cfg.save_freq
    log_freq = max(1, cfg.log_freq)
    checkpoints_dir = Path(output_dir) / "checkpoints"

    optimization_step = resume_step
    interaction_step = resume_interaction
    last_interaction_message: dict | None = None

    num_params = sum(p.numel() for p in policy.parameters())
    logging.info(
        f"[LEARNER] Policy params: {num_params}. "
        f"Waiting for {online_step_before_learning} online steps before learning."
    )

    try:
        while not shutdown_event.is_set():
            process_transitions(transition_queue, online_buffer, offline_buffer, shutdown_event)
            msg = process_interactions(interaction_message_queue, shutdown_event)
            if msg is not None:
                last_interaction_message = msg
                interaction_step = int(msg.get("Interaction step", interaction_step))
                if wandb_logger is not None:
                    wandb_logger.log(msg)
                n_off = len(offline_buffer) if offline_buffer else 0
                episodic_reward = msg.get("Episodic reward")
                episodic_reward = float(episodic_reward) if episodic_reward is not None else float("nan")
                intervention_rate = msg.get("Intervention rate", 0.0)
                intervention_rate = float(intervention_rate) if intervention_rate is not None else 0.0
                logging.info(
                    f"[LEARNER] Interaction: episodic_reward={episodic_reward:.3f} "
                    f"intervention_rate={intervention_rate:.2f} "
                    f"online_buffer={len(online_buffer)} offline_buffer={n_off}"
                )

            if len(online_buffer) < online_step_before_learning:
                time.sleep(0.01)
                continue

            t0 = time.time()
            stats = trainer.training_step()
            optimization_step += 1

            if optimization_step >= cfg.steps:
                logging.info(
                    f"[LEARNER] Reached cfg.steps={cfg.steps} "
                    f"(optimization_step={optimization_step}); stopping training loop"
                )
                break

            if optimization_step % push_freq == 0:
                push_weights_to_queue(parameters_queue, algorithm)
                logging.info(f"[LEARNER] Pushed weights at optimization step {optimization_step}")

            if optimization_step % log_freq == 0:
                log_dict = stats.to_log_dict()
                hz = 1.0 / (time.time() - t0 + 1e-9)
                n_off = len(offline_buffer) if offline_buffer else 0
                logging.info(
                    f"[LEARNER] step={optimization_step} "
                    f"loss_critic={log_dict.get('loss_critic', float('nan')):.4f} "
                    f"loss_actor={log_dict.get('loss_actor', float('nan')):.4f} "
                    f"loss_dc={log_dict.get('loss_discrete_critic', float('nan')):.4f} "
                    f"temp={log_dict.get('temperature', float('nan')):.4f} "
                    f"online_buf={len(online_buffer)} offline_buf={n_off} "
                    f"opt_hz={hz:.1f}"
                )
                if wandb_logger is not None:
                    wandb_logger.log({**log_dict, "optimization_step": optimization_step})

            if cfg.save_checkpoint and optimization_step % save_freq == 0:
                _save(
                    checkpoints_dir,
                    optimization_step,
                    interaction_step,
                    policy,
                    algorithm,
                    online_buffer,
                    offline_buffer,
                    keep_last=cfg.keep_last_checkpoints,
                )

    except KeyboardInterrupt:
        logging.info("[LEARNER] KeyboardInterrupt; shutting down")
    finally:
        shutdown_event.set()
        if cfg.save_checkpoint and optimization_step > 0:
            _save(
                checkpoints_dir,
                optimization_step,
                interaction_step,
                policy,
                algorithm,
                online_buffer,
                offline_buffer,
                keep_last=cfg.keep_last_checkpoints,
            )
        logging.info("[LEARNER] Stopping gRPC server")
        server.stop(SHUTDOWN_TIMEOUT)
        logging.info(f"[LEARNER] Done. Final optimization_step={optimization_step}")
        _ = last_interaction_message


def _save(
    checkpoints_dir: Path,
    step: int,
    interaction_step: int,
    policy: GaussianActorNetwork,
    algorithm: SACAlgorithm,
    online_buffer: ReplayBuffer,
    offline_buffer: ReplayBuffer | None,
    keep_last: int = 3,
) -> None:
    """Atomically write a numbered checkpoint (model+algo+optims+buffers) and bump ``last``."""
    ckpt_dir = checkpoints_dir / f"{step:08d}"
    logging.info(f"[LEARNER] Saving checkpoint to {ckpt_dir}")
    save_checkpoint(
        checkpoint_dir=ckpt_dir,
        step=step,
        policy=policy,
        algorithm=algorithm,
        optimizers=algorithm.get_optimizers(),
        interaction_step=interaction_step,
    )
    save_buffer(ckpt_dir, online_buffer, name="online")
    if offline_buffer is not None and len(offline_buffer) > 0:
        save_buffer(ckpt_dir, offline_buffer, name="offline")
    update_last_checkpoint(ckpt_dir)
    _prune_old_checkpoints(checkpoints_dir, keep_last)


def _prune_old_checkpoints(checkpoints_dir: Path, keep_last: int) -> None:
    """Delete numbered checkpoint dirs beyond the newest ``keep_last``.

    Buffers make each checkpoint heavy (online+offline can be hundreds of MB),
    so unbounded retention fills the disk. ``keep_last <= 0`` disables pruning.
    """
    if keep_last <= 0:
        return
    numbered = sorted(
        (d for d in checkpoints_dir.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )
    for stale in numbered[:-keep_last]:
        logging.info(f"[LEARNER] Pruning old checkpoint {stale}")
        shutil.rmtree(stale, ignore_errors=True)


def _maybe_make_wandb(cfg: TrainConfig):
    """Return a thin wandb shim if wandb is enabled AND importable, else None."""
    if not getattr(cfg.wandb, "enable", False):
        return None
    try:
        import wandb
    except ImportError:
        logging.warning("[LEARNER] wandb.enable=true but wandb is not installed; logging to stdout only.")
        return None

    run = wandb.init(project=cfg.wandb.project, name=cfg.job_name)

    class _WandbShim:
        def log(self, d: dict) -> None:
            run.log(d)

    return _WandbShim()


def main() -> None:
    parser = argparse.ArgumentParser(description="HIL-RL learner server.")
    parser.add_argument("--config", required=True, help="Path to the JSON train config.")
    parser.add_argument(
        "--demos",
        default="data/demos.pt",
        help="Path to offline demos.pt (skipped if the file does not exist).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output dir for checkpoints/logs (defaults to cfg.output_dir or outputs/<job_name>).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from a checkpoint dir / output_dir / 'last' pointer: restores BOTH "
        "buffers + policy/algorithm/optimizers + step counters (skips the demos seed).",
    )
    parser.add_argument(
        "--bc-warmstart",
        default=None,
        help="BC warm-start checkpoint (.pt with {policy, discrete_critic}) loaded into the "
        "learner before training (DESIGN §2.1). Ignored on --resume.",
    )
    parser.add_argument(
        "--critic-pretrain-steps",
        type=int,
        default=0,
        help="Actor-frozen offline critic warm-up steps before online actor updates (DESIGN §2.2).",
    )
    parser.add_argument(
        "--critic-pretrain-q-abs-max",
        type=float,
        default=None,
        help="Divergence bound on demo-(s,a) |Q| during critic pretrain (default 10/(1-discount)); "
        "exceeding it aborts with the actor still frozen (protects the BC init).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    output_dir = args.output_dir or cfg.output_dir or f"outputs/{cfg.job_name}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logging.info(f"[LEARNER] Loaded config {args.config}; output_dir={output_dir}")

    train(
        cfg,
        demos_path=args.demos,
        output_dir=output_dir,
        resume_from=args.resume,
        bc_warmstart_path=args.bc_warmstart,
        critic_pretrain_steps=args.critic_pretrain_steps,
        critic_pretrain_q_abs_max=args.critic_pretrain_q_abs_max,
    )


if __name__ == "__main__":
    main()
