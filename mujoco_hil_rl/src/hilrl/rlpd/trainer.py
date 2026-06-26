"""RL training-step orchestrator, ported from LeRobot's ``rl/trainer.py``.

Standalone version: the LeRobot ``PolicyProcessorPipeline`` preprocessor is replaced
with a ``core.normalize.Normalizer`` applied to the ``state`` / ``next_state`` of each
sampled batch before ``Agent.update`` (CONTRACTS.md normalizer usage point #2).

Normalization scope (mirrors lerobot ``preprocess_rl_batch`` / ``process_observation``):
  - ``state`` and ``next_state`` obs dicts are normalized (images MEAN_STD, state MIN_MAX);
  - ``action`` is NOT normalized here -- it is stored at env scale. For the gym_hil
    config the ACTION stats are min=[-1,-1,-1] / max=[1,1,1], so MIN_MAX maps [-1,1] ->
    [-1,1], i.e. the identity. If the SAC algorithm needs normalized actions it derives
    them internally per forward batch (see CONTRACTS.md), matching lerobot which also
    leaves the stored action untouched at this point.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..core.normalize import Normalizer
from ..core.types import BatchTransition, TrainingStats
from .mixer import DataMixer


class RLTrainer:
    """Unified training-step orchestrator.

    Holds the algorithm, a :class:`DataMixer`, and an optional :class:`Normalizer`
    applied to the obs of each sampled batch.

    Args:
        algorithm: object exposing ``update(iterator) -> TrainingStats`` and,
            optionally, ``make_optimizers_and_scheduler()`` / ``configure_data_iterator(...)``.
            Typed ``Any`` so a stub/Mock can be used without importing M2's SAC.
        data_mixer: the online/offline mixer feeding batches.
        batch_size: per-step batch size requested from the mixer.
        normalizer: optional ``Normalizer``; when given, obs of each batch are
            normalized before ``algorithm.update``.
        async_prefetch / queue_size: forwarded to the data iterator.
    """

    def __init__(
        self,
        algorithm: Any,
        data_mixer: DataMixer,
        batch_size: int,
        *,
        normalizer: Normalizer | None = None,
        async_prefetch: bool = True,
        queue_size: int = 2,
    ):
        self.algorithm = algorithm
        self.data_mixer = data_mixer
        self.batch_size = batch_size
        self._normalizer = normalizer
        self.async_prefetch = async_prefetch
        self.queue_size = queue_size

        self._iterator: Iterator[BatchTransition] | None = None

        # Build optimizers once on the learner side, if the algorithm supports it.
        make_opt = getattr(self.algorithm, "make_optimizers_and_scheduler", None)
        if callable(make_opt):
            make_opt()

    def _build_data_iterator(self) -> Iterator[BatchTransition]:
        """Create a fresh algorithm-configured iterator (optionally normalized)."""
        configure = getattr(self.algorithm, "configure_data_iterator", None)
        if callable(configure):
            raw = configure(
                data_mixer=self.data_mixer,
                batch_size=self.batch_size,
                async_prefetch=self.async_prefetch,
                queue_size=self.queue_size,
            )
        else:
            raw = self.data_mixer.get_iterator(
                batch_size=self.batch_size,
                async_prefetch=self.async_prefetch,
                queue_size=self.queue_size,
            )
        if self._normalizer is not None:
            return _PreprocessedIterator(raw, self._normalizer)
        return raw

    def reset_data_iterator(self) -> None:
        """Discard the current iterator so it will be rebuilt lazily next step."""
        self._iterator = None

    def set_data_mixer(self, data_mixer: DataMixer, *, reset: bool = True) -> None:
        """Swap the active data mixer, optionally resetting the iterator."""
        self.data_mixer = data_mixer
        if reset:
            self.reset_data_iterator()

    def training_step(self) -> TrainingStats:
        """Run one training step (algorithm-agnostic)."""
        if self._iterator is None:
            self._iterator = self._build_data_iterator()
        return self.algorithm.update(self._iterator)


def preprocess_rl_batch(normalizer: Normalizer, batch: BatchTransition) -> BatchTransition:
    """Normalize RL observations only (``state`` + ``next_state``), in place.

    Mirrors lerobot ``preprocess_rl_batch``: actions, rewards, dones, and
    complementary_info pass through untouched.
    """
    batch["state"] = normalizer.normalize_obs(batch["state"])
    batch["next_state"] = normalizer.normalize_obs(batch["next_state"])
    return batch


class _PreprocessedIterator:
    """Iterator wrapper that normalizes the obs of each sampled RL batch."""

    __slots__ = ("_raw", "_normalizer")

    def __init__(self, raw_iterator: Iterator[BatchTransition], normalizer: Normalizer) -> None:
        self._raw = raw_iterator
        self._normalizer = normalizer

    def __iter__(self) -> "_PreprocessedIterator":
        return self

    def __next__(self) -> BatchTransition:
        batch = next(self._raw)
        return preprocess_rl_batch(self._normalizer, batch)


__all__ = ["RLTrainer", "preprocess_rl_batch", "_PreprocessedIterator"]
