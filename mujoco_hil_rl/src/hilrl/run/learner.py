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
from hilrl.core.constants import ACTION, INFO_IS_INTERVENTION
from hilrl.core.normalize import Normalizer
from hilrl.rlpd import (
    OnlineOfflineMixer,
    ReplayBuffer,
    RLTrainer,
    SACAlgorithm,
    check_nan_in_transition,
    save_buffer,
    save_checkpoint,
    update_last_checkpoint,
)
from hilrl.rlpd.networks import GaussianActorNetwork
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


def train(cfg: TrainConfig, demos_path: str | None, output_dir: str) -> None:
    """Main learner loop: ingest actor transitions, run SAC, push weights, checkpoint."""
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

    online_buffer, offline_buffer = build_buffers(cfg, device, storage_device, demos_path)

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

    # Push initial weights so the actor starts with a valid (if random) policy.
    push_weights_to_queue(parameters_queue, algorithm)

    server = start_grpc_server(
        cfg, shutdown_event, parameters_queue, transition_queue, interaction_message_queue
    )

    online_step_before_learning = cfg.buffer.online_step_before_learning
    push_freq = cfg.actor_learner.policy_parameters_push_frequency
    save_freq = cfg.save_freq
    log_freq = max(1, cfg.log_freq)
    checkpoints_dir = Path(output_dir) / "checkpoints"

    optimization_step = 0
    interaction_step = 0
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

    train(cfg, demos_path=args.demos, output_dir=output_dir)


if __name__ == "__main__":
    main()
