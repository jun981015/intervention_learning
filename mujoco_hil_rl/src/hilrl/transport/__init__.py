"""gRPC transport layer (actor <-> learner), ported from lerobot ``transport/``.

Three-node deployment vision (user requirement): the learner (GPU server), the
actor/robot (local machine), and — in future — the human controller behind a
network-proxy InputDevice can each live on a SEPARATE node. Every host/port comes
from config (``cfg.actor_learner``); there is NO hardcoded localhost in library
code. The config default of ``127.0.0.1`` is only a single-machine convenience.

Public API::

    from hilrl.transport import (
        services_pb2, services_pb2_grpc,
        LearnerService, MAX_WORKERS, SHUTDOWN_TIMEOUT,
        send_bytes_in_chunks, receive_bytes_in_chunks,
        state_to_bytes, bytes_to_state_dict,
        transitions_to_bytes, bytes_to_transitions,
        python_object_to_bytes, bytes_to_python_object,
        grpc_channel_options, get_last_item_from_queue,
        MAX_MESSAGE_SIZE, CHUNK_SIZE,
    )
"""

from __future__ import annotations

from . import services_pb2, services_pb2_grpc
from .queue import get_last_item_from_queue
from .service import MAX_WORKERS, SHUTDOWN_TIMEOUT, LearnerService
from .utils import (
    CHUNK_SIZE,
    MAX_MESSAGE_SIZE,
    bytes_to_python_object,
    bytes_to_state_dict,
    bytes_to_transitions,
    grpc_channel_options,
    python_object_to_bytes,
    receive_bytes_in_chunks,
    send_bytes_in_chunks,
    state_to_bytes,
    transitions_to_bytes,
)

__all__ = [
    "services_pb2",
    "services_pb2_grpc",
    "LearnerService",
    "MAX_WORKERS",
    "SHUTDOWN_TIMEOUT",
    "send_bytes_in_chunks",
    "receive_bytes_in_chunks",
    "state_to_bytes",
    "bytes_to_state_dict",
    "transitions_to_bytes",
    "bytes_to_transitions",
    "python_object_to_bytes",
    "bytes_to_python_object",
    "grpc_channel_options",
    "get_last_item_from_queue",
    "MAX_MESSAGE_SIZE",
    "CHUNK_SIZE",
]
