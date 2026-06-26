"""Online/offline data mixing, ported from LeRobot's ``rl/data_sources/data_mixer.py``.

Standalone version: keeps the ``DataMixer`` ABC + ``OnlineOfflineMixer`` (online_ratio,
zipped async iterators) near-verbatim. Adds the CONTRACTS.md empty-offline-buffer
policy: if the offline buffer is ``None`` or empty, sample 100% online (no crash), and
automatically resume mixing once the offline buffer has at least one batch worth of data.
"""

from __future__ import annotations

import abc

from ..core.types import BatchTransition
from .buffer import ReplayBuffer, concatenate_batch_transitions


class DataMixer(abc.ABC):
    """Abstract interface for all data mixing strategies."""

    @abc.abstractmethod
    def sample(self, batch_size: int) -> BatchTransition:
        """Draw one batch of ``batch_size`` transitions."""
        raise NotImplementedError

    def get_iterator(
        self,
        batch_size: int,
        async_prefetch: bool = True,
        queue_size: int = 2,
    ):
        """Infinite iterator that yields batches."""
        while True:
            yield self.sample(batch_size)


class OnlineOfflineMixer(DataMixer):
    """Mixes transitions from an online and an offline replay buffer.

    Empty-offline-buffer policy (CONTRACTS.md): until the offline buffer holds at
    least ``n_offline`` transitions (one batch worth), every batch is sampled
    100% from the online buffer. Mixing per ``online_ratio`` resumes automatically
    once the offline buffer fills up. A ``None`` offline buffer is online-only forever.
    """

    def __init__(
        self,
        online_buffer: ReplayBuffer,
        offline_buffer: ReplayBuffer | None = None,
        online_ratio: float = 1.0,
    ):
        if not 0.0 <= online_ratio <= 1.0:
            raise ValueError(f"online_ratio must be in [0, 1], got {online_ratio}")
        self.online_buffer = online_buffer
        self.offline_buffer = offline_buffer
        self.online_ratio = online_ratio

    def _offline_ready(self, n_offline: int) -> bool:
        """True if the offline buffer can serve a full ``n_offline``-sized batch."""
        return (
            self.offline_buffer is not None
            and n_offline > 0
            and len(self.offline_buffer) >= n_offline
        )

    def sample(self, batch_size: int) -> BatchTransition:
        n_online = max(1, int(batch_size * self.online_ratio))
        n_offline = batch_size - n_online

        # Online-only fallback: no offline buffer, ratio leaves no room for offline,
        # or offline buffer not yet filled with a batch worth of data.
        if not self._offline_ready(n_offline):
            return self.online_buffer.sample(batch_size)

        online_batch = self.online_buffer.sample(n_online)
        offline_batch = self.offline_buffer.sample(n_offline)
        return concatenate_batch_transitions(online_batch, offline_batch)

    def get_iterator(
        self,
        batch_size: int,
        async_prefetch: bool = True,
        queue_size: int = 2,
    ):
        """Yield batches by composing buffer async iterators.

        Because the empty-offline fallback can change the online/offline split between
        steps, this implementation re-checks readiness each batch and lazily (re)builds
        the per-buffer iterators when the split changes. This keeps the async prefetch
        behavior of the underlying buffers while honoring the resume-mixing contract.
        """
        n_online_full = max(1, int(batch_size * self.online_ratio))
        n_offline_full = batch_size - n_online_full

        online_iter_full = None
        online_iter_solo = None
        offline_iter = None

        def make_online(bs):
            return self.online_buffer.get_iterator(
                batch_size=bs, async_prefetch=async_prefetch, queue_size=queue_size
            )

        while True:
            if self._offline_ready(n_offline_full):
                if online_iter_full is None:
                    online_iter_full = make_online(n_online_full)
                if offline_iter is None:
                    offline_iter = self.offline_buffer.get_iterator(
                        batch_size=n_offline_full,
                        async_prefetch=async_prefetch,
                        queue_size=queue_size,
                    )
                yield concatenate_batch_transitions(next(online_iter_full), next(offline_iter))
            else:
                # Online-only: drop offline iterator so it rebuilds fresh once ready.
                offline_iter = None
                if online_iter_solo is None:
                    online_iter_solo = make_online(batch_size)
                yield next(online_iter_solo)


__all__ = ["DataMixer", "OnlineOfflineMixer"]
