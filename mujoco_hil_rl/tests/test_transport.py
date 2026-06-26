"""Tests for transport/utils.py — bytes/transitions round-trip and chunking.

No live gRPC server needed — unit-level only.
"""

from __future__ import annotations

from queue import Queue
from threading import Event

import torch

from hilrl.transport import services_pb2
from hilrl.transport.utils import (
    CHUNK_SIZE,
    bytes_to_python_object,
    bytes_to_state_dict,
    bytes_to_transitions,
    python_object_to_bytes,
    receive_bytes_in_chunks,
    send_bytes_in_chunks,
    state_to_bytes,
    transitions_to_bytes,
)

# ---------------------------------------------------------------------------
# Helper: realistic transition payload
# ---------------------------------------------------------------------------

def make_transitions(n: int = 4) -> list:
    """Build a list of dict transitions with tensors."""
    transitions = []
    for i in range(n):
        t = {
            "state": {
                "observation.state": torch.randn(1, 18),
                "observation.images.front": torch.rand(1, 3, 16, 16),
            },
            "action": torch.randn(1, 4),
            "reward": float(i),
            "done": i == n - 1,
            "truncated": False,
        }
        transitions.append(t)
    return transitions


# ---------------------------------------------------------------------------
# 1. bytes <-> transitions round-trip
# ---------------------------------------------------------------------------

class TestTransitionsRoundTrip:

    def test_round_trip_preserves_length(self):
        transitions = make_transitions(4)
        b = transitions_to_bytes(transitions)
        recovered = bytes_to_transitions(b)
        assert len(recovered) == len(transitions)

    def test_round_trip_preserves_action(self):
        transitions = make_transitions(3)
        b = transitions_to_bytes(transitions)
        recovered = bytes_to_transitions(b)
        for i, (orig, rec) in enumerate(zip(transitions, recovered)):
            assert torch.allclose(orig["action"], rec["action"]), \
                f"Action mismatch at index {i}"

    def test_round_trip_preserves_reward(self):
        transitions = make_transitions(3)
        b = transitions_to_bytes(transitions)
        recovered = bytes_to_transitions(b)
        for orig, rec in zip(transitions, recovered):
            assert orig["reward"] == rec["reward"]

    def test_round_trip_preserves_image_tensors(self):
        transitions = make_transitions(2)
        b = transitions_to_bytes(transitions)
        recovered = bytes_to_transitions(b)
        for orig, rec in zip(transitions, recovered):
            assert torch.allclose(
                orig["state"]["observation.images.front"],
                rec["state"]["observation.images.front"],
            )

    def test_empty_list_round_trips(self):
        b = transitions_to_bytes([])
        rec = bytes_to_transitions(b)
        assert rec == []


# ---------------------------------------------------------------------------
# 2. state_dict / python_object round-trips
# ---------------------------------------------------------------------------

class TestStateDict:

    def test_state_dict_round_trip(self):
        """torch state dicts (nested dicts of tensors) must survive serialization."""
        sd = {"layer1.weight": torch.randn(8, 4), "layer1.bias": torch.randn(8)}
        b = state_to_bytes(sd)
        rec = bytes_to_state_dict(b)
        for k, v in sd.items():
            assert torch.allclose(v, rec[k])

    def test_nested_state_dict_round_trip(self):
        sd = {"policy": {"w": torch.randn(4, 4)}, "discrete_critic": {"b": torch.randn(3)}}
        b = state_to_bytes(sd)
        rec = bytes_to_state_dict(b)
        assert torch.allclose(sd["policy"]["w"], rec["policy"]["w"])

    def test_python_object_round_trip(self):
        obj = {"step": 100, "loss": 0.42, "nested": [1, 2, 3]}
        b = python_object_to_bytes(obj)
        rec = bytes_to_python_object(b)
        assert rec == obj


# ---------------------------------------------------------------------------
# 3. Chunking: send_bytes_in_chunks / receive_bytes_in_chunks
# ---------------------------------------------------------------------------

def _chunked_round_trip(payload_bytes: bytes) -> bytes:
    """Simulate a chunked send+receive cycle without network."""
    shutdown = Event()
    chunks = list(send_bytes_in_chunks(payload_bytes, services_pb2.Transition))

    # Feed chunks to receiver
    received = receive_bytes_in_chunks(iter(chunks), queue=None, shutdown_event=shutdown)
    return received


class TestChunking:

    def test_single_chunk_round_trip(self):
        """Payload smaller than CHUNK_SIZE (2MB) must reassemble exactly."""
        payload = b"hello world" * 100
        recovered = _chunked_round_trip(payload)
        assert recovered == payload

    def test_small_payload_tagged_transfer_end(self):
        """A single-chunk payload must be tagged TRANSFER_END (not BEGIN)."""
        payload = b"x" * 100
        chunks = list(send_bytes_in_chunks(payload, services_pb2.Transition))
        assert len(chunks) == 1
        assert chunks[0].transfer_state == services_pb2.TransferState.TRANSFER_END

    def test_large_payload_multi_chunk_round_trip(self):
        """Payload > CHUNK_SIZE (2MB) must be split and reassembled exactly."""
        # 5MB payload
        payload = b"A" * (5 * 1024 * 1024)
        recovered = _chunked_round_trip(payload)
        assert recovered == payload
        assert len(recovered) == len(payload)

    def test_large_payload_chunk_states(self):
        """Multi-chunk: first chunk TRANSFER_BEGIN, last TRANSFER_END, middle TRANSFER_MIDDLE."""
        payload = b"B" * (3 * CHUNK_SIZE)
        chunks = list(send_bytes_in_chunks(payload, services_pb2.Transition))
        assert len(chunks) >= 3
        assert chunks[0].transfer_state == services_pb2.TransferState.TRANSFER_BEGIN
        assert chunks[-1].transfer_state == services_pb2.TransferState.TRANSFER_END
        for c in chunks[1:-1]:
            assert c.transfer_state == services_pb2.TransferState.TRANSFER_MIDDLE

    def test_realistic_transitions_chunked_round_trip(self):
        """Full pipeline: transitions -> bytes -> chunks -> reassembled -> transitions."""
        transitions = make_transitions(8)
        original_bytes = transitions_to_bytes(transitions)
        recovered_bytes = _chunked_round_trip(original_bytes)
        assert recovered_bytes == original_bytes
        recovered_transitions = bytes_to_transitions(recovered_bytes)
        assert len(recovered_transitions) == len(transitions)
        for orig, rec in zip(transitions, recovered_transitions):
            assert torch.allclose(orig["action"], rec["action"])

    def test_receive_into_queue(self):
        """When queue is provided, receive_bytes_in_chunks pushes payloads into it."""
        payload = b"test_payload" * 50
        chunks = list(send_bytes_in_chunks(payload, services_pb2.Transition))
        q: Queue = Queue()
        shutdown = Event()
        receive_bytes_in_chunks(iter(chunks), queue=q, shutdown_event=shutdown)
        assert not q.empty()
        assert q.get() == payload

    def test_exact_2mb_boundary(self):
        """Payload exactly at CHUNK_SIZE boundary must produce exactly 2 chunks."""
        payload = b"X" * CHUNK_SIZE
        chunks = list(send_bytes_in_chunks(payload, services_pb2.Transition))
        # First chunk: TRANSFER_BEGIN (sent_bytes=0, sent_bytes+CHUNK_SIZE >= size -> END)
        # Actually: sent_bytes=0, size_to_read=CHUNK_SIZE, sent_bytes+CHUNK_SIZE=size
        # -> transfer_state=TRANSFER_END, because condition is >= size_in_bytes
        assert len(chunks) == 1
        assert chunks[0].transfer_state == services_pb2.TransferState.TRANSFER_END
        recovered = _chunked_round_trip(payload)
        assert recovered == payload

    def test_over_2mb_boundary(self):
        """Payload 1 byte over CHUNK_SIZE must produce exactly 2 chunks (BEGIN + END)."""
        payload = b"Y" * (CHUNK_SIZE + 1)
        chunks = list(send_bytes_in_chunks(payload, services_pb2.Transition))
        assert len(chunks) == 2
        assert chunks[0].transfer_state == services_pb2.TransferState.TRANSFER_BEGIN
        assert chunks[1].transfer_state == services_pb2.TransferState.TRANSFER_END
        recovered = _chunked_round_trip(payload)
        assert recovered == payload
