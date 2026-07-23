"""Standalone checkpoint I/O for the HIL-RL learner.

Keeps LeRobot's split checkpoint layout but with no lerobot / HubMixin dependency::

    <checkpoint_dir>/
      pretrained_model/
        model.safetensors          # policy (actor + encoder) tensors
        config.json                # optional policy config (json-serializable)
      algorithm/
        model.safetensors          # algorithm-owned tensors (critic targets, log_alpha, ...)
        config.json                # optional algorithm config
      optimizer/
        <name>.safetensors         # flattened optimizer state per optimizer
        <name>.meta.json           # param-group hyperparams + state structure
      training_state/
        training_step.json         # {"step": int, "interaction_step": int}
      buffer/
        online.pt / offline.pt     # optional, via ReplayBuffer.save_pt

Atomicity: each artifact is written to a sibling ``*.tmp`` path / temp dir and then
atomically renamed into place. Guards: a component is skipped entirely when it has
nothing to save (empty / None state dict).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .buffer import ReplayBuffer

PRETRAINED_MODEL_DIR = "pretrained_model"
ALGORITHM_DIR = "algorithm"
OPTIMIZER_DIR = "optimizer"
TRAINING_STATE_DIR = "training_state"
BUFFER_DIR = "buffer"

SAFETENSORS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
TRAINING_STEP_FILE = "training_step.json"


# --------------------------------------------------------------------------- #
# Low-level atomic helpers
# --------------------------------------------------------------------------- #
def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    # ``.clone()`` (not just ``.contiguous()``) breaks storage ALIASING before writing:
    # with ``shared_encoder=True`` the SAC algorithm's state_dict exposes the SAME resnet
    # encoder tensors under actor/critic/discrete-critic key prefixes, and
    # ``safetensors.save_file`` refuses shared storage. Cloning writes each key as an
    # independent copy; ``load_state_dict`` re-ties them into the one shared module on
    # resume, so this is correct (and required for the checkpoint/resume path to work at
    # all on the real banana network). Contiguity is preserved by the trailing call.
    cpu_tensors = {k: v.detach().cpu().clone().contiguous() for k, v in tensors.items()}
    save_safetensors(cpu_tensors, str(tmp))
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _extract_state_dict(obj: Any) -> dict[str, torch.Tensor]:
    """Pull a tensor state dict out of an nn.Module, an object with ``state_dict()``,
    or a raw dict. Returns {} when there is nothing to save."""
    if obj is None:
        return {}
    if hasattr(obj, "state_dict") and callable(obj.state_dict):
        sd = obj.state_dict()
    elif isinstance(obj, dict):
        sd = obj
    else:
        return {}
    return {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}


def _maybe_config_dict(obj: Any) -> dict | None:
    """Best-effort extraction of a json-serializable config dict from a module/algo."""
    cfg = getattr(obj, "config", None)
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        return cfg
    if hasattr(cfg, "__dict__"):
        try:
            json.dumps(cfg.__dict__)
            return cfg.__dict__
        except (TypeError, ValueError):
            return None
    return None


# --------------------------------------------------------------------------- #
# Optimizer (de)serialization
# --------------------------------------------------------------------------- #
def _flatten_optimizer_state(opt: torch.optim.Optimizer) -> tuple[dict[str, torch.Tensor], dict]:
    """Flatten an optimizer's ``state_dict`` into (tensors, meta).

    Tensors go into a safetensors file keyed ``state.<param_idx>.<name>``; non-tensor
    state entries and the param-group hyperparameters go into a json meta blob.
    """
    sd = opt.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    meta_state: dict[str, dict[str, Any]] = {}
    for pidx, pstate in sd.get("state", {}).items():
        meta_state[str(pidx)] = {}
        for name, val in pstate.items():
            if isinstance(val, torch.Tensor):
                tensors[f"state.{pidx}.{name}"] = val
                meta_state[str(pidx)][name] = {"__tensor__": True}
            else:
                meta_state[str(pidx)][name] = val
    meta = {"param_groups": sd.get("param_groups", []), "state_meta": meta_state}
    return tensors, meta


def _unflatten_optimizer_state(tensors: dict[str, torch.Tensor], meta: dict) -> dict:
    """Rebuild an optimizer ``state_dict`` from (tensors, meta)."""
    state: dict[int, dict[str, Any]] = {}
    for pidx_str, entries in meta.get("state_meta", {}).items():
        pidx = int(pidx_str)
        state[pidx] = {}
        for name, val in entries.items():
            if isinstance(val, dict) and val.get("__tensor__"):
                state[pidx][name] = tensors[f"state.{pidx}.{name}"]
            else:
                state[pidx][name] = val
    return {"state": state, "param_groups": meta.get("param_groups", [])}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def save_checkpoint(
    checkpoint_dir: str | Path,
    step: int,
    policy: Any = None,
    algorithm: Any = None,
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    *,
    interaction_step: int = 0,
    policy_config: dict | None = None,
    algorithm_config: dict | None = None,
) -> Path:
    """Save a full training checkpoint, atomically, in the split layout.

    Components with nothing to save are skipped. The ``training_state`` file is
    always written (it is the resume anchor).

    Args:
        checkpoint_dir: destination directory (created if needed).
        step: optimization step.
        policy: policy module (or object with ``state_dict()``).
        algorithm: algorithm holding critic targets / log_alpha (object with ``state_dict()``).
        optimizers: mapping name -> torch optimizer.
        interaction_step: RL interaction-step counter.
        policy_config / algorithm_config: optional json-serializable config dicts;
            if None, a best-effort dict is pulled from ``obj.config``.

    Returns:
        The checkpoint directory path.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # --- policy ---
    policy_sd = _extract_state_dict(policy)
    if policy_sd:
        pdir = checkpoint_dir / PRETRAINED_MODEL_DIR
        _atomic_save_safetensors(policy_sd, pdir / SAFETENSORS_FILE)
        pcfg = policy_config if policy_config is not None else _maybe_config_dict(policy)
        if pcfg is not None:
            _atomic_write_json(pcfg, pdir / CONFIG_FILE)

    # --- algorithm (critic targets, log_alpha, ...) ---
    algo_sd = _extract_state_dict(algorithm)
    if algo_sd:
        adir = checkpoint_dir / ALGORITHM_DIR
        _atomic_save_safetensors(algo_sd, adir / SAFETENSORS_FILE)
        acfg = algorithm_config if algorithm_config is not None else _maybe_config_dict(algorithm)
        if acfg is not None:
            _atomic_write_json(acfg, adir / CONFIG_FILE)

    # --- optimizers ---
    if optimizers:
        odir = checkpoint_dir / OPTIMIZER_DIR
        for name, opt in optimizers.items():
            if opt is None:
                continue
            tensors, meta = _flatten_optimizer_state(opt)
            _atomic_write_json(meta, odir / f"{name}.meta.json")
            if tensors:
                _atomic_save_safetensors(tensors, odir / f"{name}.safetensors")

    # --- training state (always) ---
    _atomic_write_json(
        {"step": int(step), "interaction_step": int(interaction_step)},
        checkpoint_dir / TRAINING_STATE_DIR / TRAINING_STEP_FILE,
    )

    return checkpoint_dir


def load_checkpoint(
    checkpoint_dir: str | Path,
    policy: Any = None,
    algorithm: Any = None,
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, int]:
    """Load a checkpoint in place into the provided objects.

    Each component is loaded only if its artifact exists. Modules are loaded via
    ``load_state_dict``; an algorithm exposing ``load_state_dict(sd, device=...)``
    (lerobot RLAlgorithm signature) is supported too.

    Returns:
        ``{"step": int, "interaction_step": int}`` from ``training_step.json``
        (zeros if missing).
    """
    checkpoint_dir = Path(checkpoint_dir)

    # --- policy ---
    ppath = checkpoint_dir / PRETRAINED_MODEL_DIR / SAFETENSORS_FILE
    if policy is not None and ppath.exists():
        tensors = load_safetensors(str(ppath))
        policy.load_state_dict(tensors)
        if hasattr(policy, "to"):
            policy.to(device)

    # --- algorithm ---
    apath = checkpoint_dir / ALGORITHM_DIR / SAFETENSORS_FILE
    if algorithm is not None and apath.exists():
        tensors = load_safetensors(str(apath))
        load_fn = getattr(algorithm, "load_state_dict", None)
        if callable(load_fn):
            try:
                load_fn(tensors, device=device)
            except TypeError:
                load_fn(tensors)

    # --- optimizers ---
    if optimizers:
        odir = checkpoint_dir / OPTIMIZER_DIR
        for name, opt in optimizers.items():
            if opt is None:
                continue
            meta_path = odir / f"{name}.meta.json"
            if not meta_path.exists():
                continue
            meta = _read_json(meta_path)
            st_path = odir / f"{name}.safetensors"
            tensors = load_safetensors(str(st_path)) if st_path.exists() else {}
            opt.load_state_dict(_unflatten_optimizer_state(tensors, meta))

    # --- training state ---
    tspath = checkpoint_dir / TRAINING_STATE_DIR / TRAINING_STEP_FILE
    if tspath.exists():
        ts = _read_json(tspath)
        return {
            "step": int(ts.get("step", 0)),
            "interaction_step": int(ts.get("interaction_step", 0)),
        }
    return {"step": 0, "interaction_step": 0}


# --------------------------------------------------------------------------- #
# Buffer save/load hooks (delegate to ReplayBuffer.save_pt / from_pt)
# --------------------------------------------------------------------------- #
def save_buffer(checkpoint_dir: str | Path, buffer: ReplayBuffer, name: str = "online") -> Path | None:
    """Save a replay buffer's transitions as ``buffer/<name>.pt`` (atomic).

    Skips (returns None) when the buffer is empty.
    """
    if buffer is None or len(buffer) == 0:
        return None
    bdir = Path(checkpoint_dir) / BUFFER_DIR
    bdir.mkdir(parents=True, exist_ok=True)
    final = bdir / f"{name}.pt"
    # Write to a temp file in the same dir, then atomically rename.
    fd, tmp_name = tempfile.mkstemp(suffix=".pt", dir=str(bdir))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        buffer.save_pt(tmp)
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            tmp.unlink()
    return final


def load_buffer(
    checkpoint_dir: str | Path, name: str = "online", **from_pt_kwargs: Any
) -> ReplayBuffer | None:
    """Load a replay buffer from ``buffer/<name>.pt`` (or None if absent)."""
    path = Path(checkpoint_dir) / BUFFER_DIR / f"{name}.pt"
    if not path.exists():
        return None
    return ReplayBuffer.from_pt(path, **from_pt_kwargs)


def update_last_checkpoint(checkpoint_dir: str | Path, last_link: str | Path | None = None) -> None:
    """Point a ``last`` symlink at ``checkpoint_dir`` (best effort, atomic-ish).

    Mirrors lerobot's ``update_last_checkpoint``: ``last`` lives next to the numbered
    checkpoint dirs (i.e. in the parent of ``checkpoint_dir``).
    """
    checkpoint_dir = Path(checkpoint_dir)
    link = Path(last_link) if last_link is not None else checkpoint_dir.parent / "last"
    tmp = link.with_name(link.name + ".tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    try:
        tmp.symlink_to(checkpoint_dir.resolve(), target_is_directory=True)
        os.replace(tmp, link)
    except OSError:
        # Filesystems without symlink support: fall back to a small text pointer.
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        _atomic_write_json({"checkpoint": str(checkpoint_dir.resolve())}, link.with_suffix(".json"))


__all__ = [
    "save_checkpoint",
    "load_checkpoint",
    "save_buffer",
    "load_buffer",
    "update_last_checkpoint",
    "PRETRAINED_MODEL_DIR",
    "ALGORITHM_DIR",
    "OPTIMIZER_DIR",
    "TRAINING_STATE_DIR",
    "BUFFER_DIR",
]
