"""gateway_client.py — msgpack codec, bounded timeouts, frame_id pacing (CONTRACTS §3, §4)."""

import time

import numpy as np
import pytest

from fake_gateway import FakeGateway
from helpers import free_endpoint

from realhil.env.gateway_client import GatewayClient, GatewayTimeout, pack, unpack


def test_codec_float32_le_and_bytes_roundtrip():
    a = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 2.0], dtype=np.float32)
    msg = {"cmd": "step", "action": a, "seq": 7, "blob": b"\x00\x01\x02", "t": 1.5}
    out = unpack(pack(msg))
    assert out["cmd"] == "step"
    assert out["seq"] == 7
    assert out["blob"] == b"\x00\x01\x02"
    assert isinstance(out["action"], np.ndarray)
    assert out["action"].dtype == np.float32
    assert np.array_equal(out["action"], a)


def test_bounded_timeout_dead_peer_raises_not_hangs():
    # No server bound -> recv must time out (bounded), never hang.
    ep = free_endpoint()
    client = GatewayClient(ep, recv_timeout_ms=300)
    t0 = time.time()
    with pytest.raises(GatewayTimeout):
        client.step(np.zeros(7, dtype=np.float32), seq=1)
    assert time.time() - t0 < 2.0  # returned promptly, did not hang
    client.close()


def test_step_reset_roundtrip_over_fake_gateway():
    ep = free_endpoint()
    with FakeGateway(ep) as gw:  # noqa: F841
        client = GatewayClient(ep, recv_timeout_ms=2000)
        rep = client.reset()
        assert "obs" in rep and rep["obs"]["state"].shape == (7,)
        rep = client.step(np.zeros(7, dtype=np.float32), seq=1)
        assert rep["step_valid"] is True
        assert rep["executed_action"].shape == (7,)
        assert rep["gateway_state"] == "POLICY"
        client.close()


def test_duplicate_frame_id_is_rejected_as_stale():
    # Gateway re-serves the SAME frame_id at step 2 -> client forces step_valid=false.
    ep = free_endpoint()
    with FakeGateway(ep, duplicate_frame_steps={2}) as gw:  # noqa: F841
        client = GatewayClient(ep, recv_timeout_ms=2000)
        client.reset()
        r1 = client.step(np.zeros(7, dtype=np.float32), seq=1)
        assert r1["step_valid"] is True and r1["_frame_stale"] is False
        r2 = client.step(np.zeros(7, dtype=np.float32), seq=2)
        assert r2["_frame_stale"] is True
        assert r2["step_valid"] is False  # stale double-serve dropped
        client.close()


def test_status_pub_optional():
    ep = free_endpoint()
    status_ep = free_endpoint()
    with FakeGateway(ep, status_endpoint=status_ep) as gw:  # noqa: F841
        client = GatewayClient(ep, recv_timeout_ms=2000, status_endpoint=status_ep)
        client.reset()
        for i in range(5):
            client.step(np.zeros(7, dtype=np.float32), seq=i + 1)
        time.sleep(0.1)
        msg = client.poll_status()  # logging-only; may be None if nothing buffered yet
        assert msg is None or "gateway_state" in msg
        client.close()
