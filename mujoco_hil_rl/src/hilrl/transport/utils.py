"""Transport (de)serialization + chunked gRPC streaming helpers.

Ported from lerobot ``transport/utils.py`` with the lerobot ``Transition`` import
dropped (this repo's transitions are plain dicts / ``core.types.Transition``).

Chunking protocol (TRANSFER_BEGIN/MIDDLE/END state machine, 2 MB chunks) and the
retry-enabled gRPC channel options are kept byte-for-byte compatible so a hil-rl
actor and learner negotiate exactly like the lerobot pair did.
"""

from __future__ import annotations

import io
import json
import logging
import pickle  # nosec B403: internal serialization only
from queue import Queue
from threading import Event
from typing import Any

import torch

from . import services_pb2

# FIX for protobuf: assign the enum to a variable and ignore the type error once.
TransferState = services_pb2.TransferState  # type: ignore[attr-defined]

CHUNK_SIZE = 2 * 1024 * 1024  # 2 MB
MAX_MESSAGE_SIZE = 4 * 1024 * 1024  # 4 MB


def bytes_buffer_size(buffer: io.BytesIO) -> int:
    buffer.seek(0, io.SEEK_END)
    result = buffer.tell()
    buffer.seek(0)
    return result


def send_bytes_in_chunks(buffer: bytes, message_class: Any, log_prefix: str = "", silent: bool = True):
    """Yield ``message_class`` protos carrying ``buffer`` in <=CHUNK_SIZE pieces.

    The first chunk is tagged TRANSFER_BEGIN, the last TRANSFER_END, and any
    middle chunks TRANSFER_MIDDLE. A single-chunk payload is tagged TRANSFER_END.
    """
    bytes_buffer: io.BytesIO = io.BytesIO(buffer)
    size_in_bytes = bytes_buffer_size(bytes_buffer)

    sent_bytes = 0
    logging_method = logging.info if not silent else logging.debug
    logging_method(f"{log_prefix} Buffer size {size_in_bytes / 1024 / 1024} MB with")

    while sent_bytes < size_in_bytes:
        transfer_state = TransferState.TRANSFER_MIDDLE

        if sent_bytes + CHUNK_SIZE >= size_in_bytes:
            transfer_state = TransferState.TRANSFER_END
        elif sent_bytes == 0:
            transfer_state = TransferState.TRANSFER_BEGIN

        size_to_read = min(CHUNK_SIZE, size_in_bytes - sent_bytes)
        chunk = bytes_buffer.read(size_to_read)

        yield message_class(transfer_state=transfer_state, data=chunk)
        sent_bytes += size_to_read
        logging_method(f"{log_prefix} Sent {sent_bytes}/{size_in_bytes} bytes with state {transfer_state}")

    logging_method(f"{log_prefix} Published {sent_bytes / 1024 / 1024} MB")


def receive_bytes_in_chunks(
    iterator, queue: Queue | None, shutdown_event: Event, log_prefix: str = ""
):
    """Reassemble chunked messages from ``iterator`` into full byte payloads.

    When ``queue`` is given, each completed payload is pushed onto it and the loop
    continues (server-side streaming consumer). When ``queue`` is None the first
    completed payload is returned (single-shot receive).
    """
    bytes_buffer = io.BytesIO()
    step = 0

    logging.info(f"{log_prefix} Starting receiver")
    for item in iterator:
        logging.debug(f"{log_prefix} Received item")
        if shutdown_event.is_set():
            logging.info(f"{log_prefix} Shutting down receiver")
            return

        if item.transfer_state == TransferState.TRANSFER_BEGIN:
            bytes_buffer.seek(0)
            bytes_buffer.truncate(0)
            bytes_buffer.write(item.data)
            logging.debug(f"{log_prefix} Received data at step 0")
            step = 0
        elif item.transfer_state == TransferState.TRANSFER_MIDDLE:
            bytes_buffer.write(item.data)
            step += 1
            logging.debug(f"{log_prefix} Received data at step {step}")
        elif item.transfer_state == TransferState.TRANSFER_END:
            bytes_buffer.write(item.data)
            logging.debug(f"{log_prefix} Received data at end size {bytes_buffer_size(bytes_buffer)}")

            if queue is not None:
                queue.put(bytes_buffer.getvalue())
            else:
                return bytes_buffer.getvalue()

            bytes_buffer.seek(0)
            bytes_buffer.truncate(0)
            step = 0
            logging.debug(f"{log_prefix} Queue updated")
        else:
            logging.warning(f"{log_prefix} Received unknown transfer state {item.transfer_state}")
            raise ValueError(f"Received unknown transfer state {item.transfer_state}")


# --------------------------------------------------------------------------- #
# bytes <-> object serializers
# --------------------------------------------------------------------------- #
def state_to_bytes(state_dict: Any) -> bytes:
    """Serialize a (possibly nested) torch state dict for transmission."""
    bytes_buffer = io.BytesIO()
    torch.save(state_dict, bytes_buffer)
    return bytes_buffer.getvalue()


def bytes_to_state_dict(buffer: bytes) -> Any:
    bytes_buffer = io.BytesIO(buffer)
    bytes_buffer.seek(0)
    # weights_only=False: the weight push is a nested dict {"policy": sd, ...}.
    return torch.load(bytes_buffer, weights_only=False)


def python_object_to_bytes(python_object: Any) -> bytes:
    return pickle.dumps(python_object)


def bytes_to_python_object(buffer: bytes) -> Any:
    bytes_buffer = io.BytesIO(buffer)
    bytes_buffer.seek(0)
    return pickle.load(bytes_buffer)  # nosec B301: internal trusted payload


def transitions_to_bytes(transitions: list) -> bytes:
    bytes_buffer = io.BytesIO()
    torch.save(transitions, bytes_buffer)
    return bytes_buffer.getvalue()


def bytes_to_transitions(buffer: bytes) -> list:
    bytes_buffer = io.BytesIO(buffer)
    bytes_buffer.seek(0)
    # weights_only=False: transitions carry python dicts / floats alongside tensors.
    return torch.load(bytes_buffer, weights_only=False)


# --------------------------------------------------------------------------- #
# gRPC channel options (retry service config + message-size limits)
# --------------------------------------------------------------------------- #
def grpc_channel_options(
    max_receive_message_length: int = MAX_MESSAGE_SIZE,
    max_send_message_length: int = MAX_MESSAGE_SIZE,
    enable_retries: bool = True,
    initial_backoff: str = "0.1s",
    max_attempts: int = 5,
    backoff_multiplier: float = 2,
    max_backoff: str = "2s",
):
    service_config = {
        "methodConfig": [
            {
                "name": [{}],  # applies to ALL methods in ALL services
                "retryPolicy": {
                    "maxAttempts": max_attempts,
                    "initialBackoff": initial_backoff,
                    "maxBackoff": max_backoff,
                    "backoffMultiplier": backoff_multiplier,
                    "retryableStatusCodes": ["UNAVAILABLE", "DEADLINE_EXCEEDED"],
                },
            }
        ]
    }
    service_config_json = json.dumps(service_config)
    retries_option = 1 if enable_retries else 0

    return [
        ("grpc.max_receive_message_length", max_receive_message_length),
        ("grpc.max_send_message_length", max_send_message_length),
        ("grpc.enable_retries", retries_option),
        ("grpc.service_config", service_config_json),
    ]
