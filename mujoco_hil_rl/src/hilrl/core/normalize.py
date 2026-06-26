"""Torch-based, device-agnostic normalization.

Lives in core (NOT in env wrappers): the replay buffer stores RAW observations
(images float [0,1] CHW, raw state, raw action). The ``Normalizer`` is applied
at exactly two points:
  (a) actor inference  — normalize obs before ``Agent.select_action``;
  (b) trainer batch sampling — normalize obs (and, where relevant, action) after
      ``buffer.sample`` / mixing, before ``Agent.update``.

Modes per key are driven by ``normalization_mapping`` (feature-type -> mode) and
``dataset_stats`` (per-key mean/std or min/max), both from the JSON config.

MEAN_STD:  x' = (x - mean) / (std + eps)
MIN_MAX:   x' = 2 * (x - min) / (max - min) - 1          (maps to [-1, 1])
IDENTITY:  passthrough

Missing keys are a no-op (passthrough), so partial obs dicts are safe.

Action unnormalize trick: only the continuous dims are (un)normalized. The
discrete gripper dim is the LAST action dim (DISCRETE_DIMENSION_INDEX = -1) and
passes through untouched (mirrors lerobot actor.py:317-323).
"""

from __future__ import annotations

import logging

import torch

from .constants import ACTION, DISCRETE_DIMENSION_INDEX, OBS_IMAGE

MEAN_STD = "MEAN_STD"
MIN_MAX = "MIN_MAX"
IDENTITY = "IDENTITY"

_EPS = 1e-8


def _feature_type_for_key(key: str) -> str:
    """Map a LeRobot obs/action key to its feature-type bucket."""
    if key.startswith(OBS_IMAGE):
        return "VISUAL"
    if key == ACTION:
        return "ACTION"
    if key.endswith("environment_state"):
        return "ENV"
    return "STATE"


class Normalizer:
    """Normalize/unnormalize obs dicts and actions from config stats.

    Args:
        normalization_mapping: feature-type ("VISUAL"/"STATE"/"ENV"/"ACTION") -> mode str.
        dataset_stats: per-key dict, either {"mean","std"} or {"min","max"}.
        device: torch device for the cached stat tensors.
        num_discrete_actions: if set, the last action dim is treated as a discrete
            gripper index and is NOT (un)normalized.
    """

    def __init__(
        self,
        normalization_mapping: dict[str, str],
        dataset_stats: dict[str, dict[str, list[float]]] | None,
        device: str | torch.device = "cpu",
        num_discrete_actions: int | None = None,
    ):
        self.normalization_mapping = dict(normalization_mapping)
        self.device = torch.device(device)
        self.num_discrete_actions = num_discrete_actions
        self._buffers: dict[str, dict[str, torch.Tensor]] = {}

        for key, stats in (dataset_stats or {}).items():
            entry: dict[str, torch.Tensor] = {}
            for stat_name, values in stats.items():
                t = torch.tensor(values, dtype=torch.float32, device=self.device)
                if key.startswith(OBS_IMAGE) and t.ndim == 1:
                    # image stats are per-channel; broadcast over (C, H, W)
                    t = t.view(-1, 1, 1)
                entry[stat_name] = t
            self._buffers[key] = entry

            # Warn (once per key) when a key has a normalization mode that needs
            # stats it doesn't carry — e.g. MEAN_STD mode but no mean/std entry.
            # These keys silently no-op at runtime, which is easy to miss.
            mode = self._mode_for_key(key)
            if mode == MEAN_STD and not ("mean" in entry and "std" in entry):
                logging.warning(
                    f"[NORMALIZER] key {key!r} has MEAN_STD mode but missing/unusable "
                    f"mean/std stats; normalization will be a no-op for this key"
                )
            elif mode == MIN_MAX and not ("min" in entry and "max" in entry):
                logging.warning(
                    f"[NORMALIZER] key {key!r} has MIN_MAX mode but missing/unusable "
                    f"min/max stats; normalization will be a no-op for this key"
                )

    def _mode_for_key(self, key: str) -> str:
        ftype = _feature_type_for_key(key)
        return self.normalization_mapping.get(ftype, IDENTITY)

    def to(self, device: str | torch.device) -> "Normalizer":
        self.device = torch.device(device)
        for entry in self._buffers.values():
            for name, t in entry.items():
                entry[name] = t.to(self.device)
        return self

    # ---- core element-wise ops on a slice [..., :stat_dim] ----
    def _normalize_tensor(self, key: str, x: torch.Tensor) -> torch.Tensor:
        stats = self._buffers.get(key)
        if stats is None:
            return x
        mode = self._mode_for_key(key)
        if mode == MEAN_STD and "mean" in stats:
            mean = stats["mean"].to(x.device)
            std = stats["std"].to(x.device)
            return (x - mean) / (std + _EPS)
        if mode == MIN_MAX and "min" in stats:
            lo = stats["min"].to(x.device)
            hi = stats["max"].to(x.device)
            return 2.0 * (x - lo) / (hi - lo + _EPS) - 1.0
        return x

    def _unnormalize_tensor(self, key: str, x: torch.Tensor) -> torch.Tensor:
        stats = self._buffers.get(key)
        if stats is None:
            return x
        mode = self._mode_for_key(key)
        if mode == MEAN_STD and "mean" in stats:
            mean = stats["mean"].to(x.device)
            std = stats["std"].to(x.device)
            return x * (std + _EPS) + mean
        if mode == MIN_MAX and "min" in stats:
            lo = stats["min"].to(x.device)
            hi = stats["max"].to(x.device)
            return (x + 1.0) / 2.0 * (hi - lo + _EPS) + lo
        return x

    # ---- public API ----
    def normalize_obs(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Normalize every present obs key in place-safe fashion (returns a new dict)."""
        return {k: self._normalize_tensor(k, v) for k, v in obs.items()}

    def _continuous_slice(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Split action into (continuous, discrete-tail) when discrete actions exist."""
        if self.num_discrete_actions is None:
            return a, None
        # gripper is the LAST dim (DISCRETE_DIMENSION_INDEX = -1)
        cont = a[..., :DISCRETE_DIMENSION_INDEX]
        disc = a[..., DISCRETE_DIMENSION_INDEX:]
        return cont, disc

    def normalize_action(self, a: torch.Tensor) -> torch.Tensor:
        cont, disc = self._continuous_slice(a)
        cont = self._normalize_tensor(ACTION, cont)
        if disc is None:
            return cont
        return torch.cat([cont, disc], dim=-1)

    def unnormalize_action(self, a: torch.Tensor) -> torch.Tensor:
        cont, disc = self._continuous_slice(a)
        cont = self._unnormalize_tensor(ACTION, cont)
        if disc is None:
            return cont
        return torch.cat([cont, disc.to(cont.dtype)], dim=-1)
