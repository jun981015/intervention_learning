"""realhil.env.gateway_client — actor-side ZMQ client to the ROS gateway (CONTRACTS.md §3, §4).

Implements the frozen wire contract:

* **Serialization = msgpack** (CONTRACTS.md §3): ``use_bin_type=True``; float32 arrays are
  sent as little-endian raw bytes tagged with their shape; raw JPEG frames ride as msgpack
  ``bin`` payloads. One codec here is the single source of truth — ``tests/fake_gateway.py``
  imports :func:`pack` / :func:`unpack` from this module so both ends agree byte-for-byte.
* **Bounded REQ timeouts everywhere** (CONTRACTS.md §3): a dead/slow peer surfaces as
  :class:`GatewayTimeout`, never an infinite hang. Sockets use ``LINGER=0`` and per-call
  ``RCVTIMEO``; on timeout the REQ socket is torn down and rebuilt (a timed-out REQ socket
  is otherwise stuck in the wrong ZMQ REQ/REP state).
* **frame_id pacing / master clock** (CONTRACTS.md §4): each REP carries ``frame_id`` (cam1
  sequence). The gateway parks a REQ (bounded, ≤ ``frame_wait_ms``) until a NEW cam1 frame
  lands, so it never double-serves. This client additionally enforces the invariant on the
  receive side: a REP whose ``frame_id`` is not strictly greater than the last accepted one
  is a stale double-serve and is forced ``step_valid=false`` (+ ``_frame_stale=true``) so the
  actor drops the tick. Duplicate/stale frame_ids therefore can never advance the buffer.
* **Per-sensor staleness** is a gateway-side decision that arrives as ``step_valid=false``
  (CONTRACTS.md §4 freshness guard); this client passes it through untouched.

7D: ``action`` and ``executed_action`` are float32[7] = [dx,dy,dz,wx,wy,wz,g].
"""

from __future__ import annotations

import logging

import msgpack
import numpy as np
import zmq

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# msgpack codec (float32 arrays -> little-endian raw bytes + shape tag)
# --------------------------------------------------------------------------- #
_F32_TAG = "__f32__"


def _default(obj):
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj).astype("<f4", copy=False)
        return {_F32_TAG: True, "shape": list(arr.shape), "data": arr.tobytes()}
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    raise TypeError(f"msgpack: unserializable type {type(obj)!r}")


def _object_hook(d):
    if _F32_TAG in d:
        return np.frombuffer(d["data"], dtype="<f4").reshape(tuple(d["shape"]))
    return d


def pack(obj) -> bytes:
    """Serialize a wire message (dicts, floats, ints, bytes, float32 ndarrays)."""
    return msgpack.packb(obj, default=_default, use_bin_type=True)


def unpack(raw: bytes) -> dict:
    """Deserialize a wire message; float32-tagged maps become ndarrays."""
    return msgpack.unpackb(raw, raw=False, object_hook=_object_hook, strict_map_key=False)


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class GatewayError(RuntimeError):
    """Base class for gateway transport errors."""


class GatewayTimeout(GatewayError):
    """A bounded REQ timed out — the gateway peer is dead or wedged."""


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
class GatewayClient:
    """ZMQ REQ (+ optional status SUB) client. All blocking calls are bounded.

    Args:
        endpoint: REQ/REP endpoint of the gateway (CONTRACTS.md §3).
        recv_timeout_ms: bounded step() receive timeout. Must comfortably exceed the
            gateway's frame park budget (``frame_wait_ms``, ≤40 ms) plus round-trip.
        reset_timeout_ms: longer bound for reset() (the reset glide + operator confirm).
        status_endpoint: optional PUB endpoint for the 5 Hz gateway-state broadcast
            (actor-side logging only). ``None`` disables the SUB socket.
    """

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:5557",
        recv_timeout_ms: int = 2000,
        reset_timeout_ms: int = 30000,
        status_endpoint: "str | None" = None,
    ) -> None:
        self.endpoint = endpoint
        self.recv_timeout_ms = int(recv_timeout_ms)
        self.reset_timeout_ms = int(reset_timeout_ms)
        self.status_endpoint = status_endpoint

        self._ctx = zmq.Context.instance()
        self._req: "zmq.Socket | None" = None
        self._open_req()

        self._status: "zmq.Socket | None" = None
        if status_endpoint is not None:
            self._status = self._ctx.socket(zmq.SUB)
            self._status.setsockopt(zmq.LINGER, 0)
            self._status.setsockopt(zmq.SUBSCRIBE, b"")
            self._status.connect(status_endpoint)

        # Master clock: last accepted cam1 frame_id (strictly monotonic).
        self._last_frame_id = -1

    # -- socket lifecycle -------------------------------------------------- #
    def _open_req(self) -> None:
        self._req = self._ctx.socket(zmq.REQ)
        self._req.setsockopt(zmq.LINGER, 0)
        self._req.setsockopt(zmq.RCVTIMEO, self.recv_timeout_ms)
        self._req.setsockopt(zmq.SNDTIMEO, self.recv_timeout_ms)
        self._req.connect(self.endpoint)

    def _reopen_req(self) -> None:
        """Rebuild the REQ socket (a timed-out REQ is stuck in the wrong FSM state)."""
        try:
            if self._req is not None:
                self._req.close(linger=0)
        except Exception:
            pass
        self._open_req()

    # -- request/reply ----------------------------------------------------- #
    def _request(self, msg: dict, timeout_ms: int) -> dict:
        assert self._req is not None
        self._req.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._req.setsockopt(zmq.SNDTIMEO, timeout_ms)
        try:
            self._req.send(pack(msg))
        except zmq.Again as e:
            self._reopen_req()
            raise GatewayTimeout(f"send timed out after {timeout_ms} ms") from e
        try:
            raw = self._req.recv()
        except zmq.Again as e:
            self._reopen_req()
            raise GatewayTimeout(f"recv timed out after {timeout_ms} ms (dead peer?)") from e
        return unpack(raw)

    def step(self, action: np.ndarray, seq: int, t_client: float = 0.0) -> dict:
        """Send one 7D action; block (bounded) for the REP with a fresh frame_id.

        Returns the REP dict (CONTRACTS.md §3): ``obs``, ``step_valid``, ``intervening``,
        ``executed_action`` (float32[7] | None), ``gateway_state``, ``eef_state``,
        ``events``, ``seq``. A stale/duplicate ``frame_id`` (double-serve) is downgraded to
        ``step_valid=false`` with ``_frame_stale=true`` so the actor drops the tick.
        """
        a = np.ascontiguousarray(action, dtype=np.float32).reshape(-1)
        rep = self._request(
            {"cmd": "step", "action": a, "seq": int(seq), "t_client": float(t_client)},
            self.recv_timeout_ms,
        )
        return self._apply_frame_pacing(rep)

    def reset(self) -> dict:
        """Trigger the gateway reset protocol (CONTRACTS.md §6); return the first obs REP."""
        rep = self._request({"cmd": "reset"}, self.reset_timeout_ms)
        # reset() re-anchors the master clock: the first served frame is always accepted.
        self._last_frame_id = -1
        return self._apply_frame_pacing(rep)

    def _apply_frame_pacing(self, rep: dict) -> dict:
        """Enforce strictly-monotonic cam1 frame_id (master clock, CONTRACTS.md §4)."""
        obs = rep.get("obs") or {}
        frame_id = int(obs.get("frame_id", -1))
        if frame_id < 0:
            # Missing frame_id. CONTRACTS §3 guarantees it is always present, so treat its
            # absence as a protocol fault: fail-closed to step_valid=false (defensive).
            rep["step_valid"] = False
            rep["_frame_stale"] = True
            logger.warning("[GATEWAY-CLIENT] missing frame_id; forcing step_valid=false")
        elif frame_id <= self._last_frame_id:
            # Stale double-serve: the gateway should have parked for a new frame. Never let
            # a duplicate-frame tick advance the buffer.
            rep["step_valid"] = False
            rep["_frame_stale"] = True
            logger.warning(
                "[GATEWAY-CLIENT] stale/duplicate frame_id %d (last=%d); forcing step_valid=false",
                frame_id,
                self._last_frame_id,
            )
        else:
            rep["_frame_stale"] = False
            self._last_frame_id = frame_id
        return rep

    # -- status SUB (optional, logging only) ------------------------------- #
    def poll_status(self) -> "dict | None":
        """Non-blocking drain of the latest gateway-state broadcast, or None."""
        if self._status is None:
            return None
        latest = None
        while True:
            try:
                raw = self._status.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            latest = unpack(raw)
        return latest

    def close(self) -> None:
        for sock in (self._req, self._status):
            try:
                if sock is not None:
                    sock.close(linger=0)
            except Exception:
                pass
        self._req = None
        self._status = None
