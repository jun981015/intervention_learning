"""Timeout-queue helper, ported from lerobot ``rl/queue.py``.

``get_last_item_from_queue`` drains a queue and returns ONLY the most recent
item. Used for the parameter queue (the actor only cares about the freshest
weights) and the learner's parameter push.

Simplified to threads-mode only (``queue.Queue``); the lerobot Darwin / mp
special-cases are dropped. This repo's config uses ``concurrency=threads``.
"""

from __future__ import annotations

from contextlib import suppress
from queue import Empty, Queue
from typing import Any


def get_last_item_from_queue(queue: Queue, block: bool = True, timeout: float = 0.1) -> Any:
    """Return the most recent item in ``queue`` (draining older items).

    Args:
        queue: the queue to drain.
        block: if True, block up to ``timeout`` for at least one item.
        timeout: blocking timeout in seconds.

    Returns:
        The newest item, or ``None`` if the queue was empty (and, when blocking,
        stayed empty for ``timeout`` seconds).
    """
    if block:
        try:
            item = queue.get(timeout=timeout)
        except Empty:
            return None
    else:
        item = None

    # Drain whatever else is queued and keep only the most recent item.
    while queue.qsize() > 0:
        with suppress(Empty):
            item = queue.get_nowait()

    return item
