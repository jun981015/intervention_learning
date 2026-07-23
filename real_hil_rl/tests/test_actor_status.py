"""Actor status broadcast — the M3->M5 status-relay contract (ros2/hil_status_relay_node.py).

Asserts the actor's ZMQ PUB emits the EXACT /hil_actor_stats JSON schema and transitions
its ``phase`` through PENDING_SUCCESS (veto hold) and NEEDS_LABEL (episode ended unlabeled,
driving M5's structural labeling gate).
"""

import threading
import time
from queue import Queue

import zmq

from fake_gateway import FakeGateway
from helpers import DummyClassifier, build_actor_components, free_endpoint, make_7d_cfg

# Mirror the M5 relay's consumer side EXACTLY: it SUBs the actor endpoint and decodes with
# realhil.env.gateway_client.unpack (msgpack, CONTRACTS §3). The test uses the same codec.
from realhil.env.gateway_client import unpack
from realhil.run.actor import (
    ACTOR_STATUS_ZMQ_ENDPOINT,
    PHASE_FAULT,
    PHASE_NEEDS_LABEL,
    PHASE_PENDING_SUCCESS,
    PHASE_RESET,
    PHASE_RUNNING,
    ActorStatusPublisher,
    act_with_policy,
    build_gateway_env,
)

_VALID_PHASES = {PHASE_RUNNING, PHASE_PENDING_SUCCESS, PHASE_NEEDS_LABEL, PHASE_RESET, PHASE_FAULT}
_TOP_KEYS = {"episode", "step", "phase", "reward_prob", "grip_pos", "actor_hz",
             "pending_success_deadline", "learner"}
_LEARNER_KEYS = {"online_buf", "offline_buf", "update_count", "last_push_t"}


def _assert_schema(msg):
    assert set(msg) == _TOP_KEYS, f"unexpected top-level keys: {set(msg)}"
    assert isinstance(msg["episode"], int)
    assert isinstance(msg["step"], int)
    assert msg["phase"] in _VALID_PHASES
    for k in ("reward_prob", "grip_pos", "actor_hz", "pending_success_deadline"):
        assert msg[k] is None or isinstance(msg[k], (int, float)), f"{k}={msg[k]!r}"
    assert set(msg["learner"]) == _LEARNER_KEYS, f"learner keys: {set(msg['learner'])}"


def test_default_status_endpoint_matches_m5_relay():
    # The relay (ros2/hil_status_relay_node.py) + hil_ui_core.ACTOR_STATUS_ZMQ_ENDPOINT SUB
    # this exact endpoint; distinct from the gateway REQ/REP on :5557.
    assert ACTOR_STATUS_ZMQ_ENDPOINT == "tcp://127.0.0.1:5558"


def test_actor_status_schema_and_phase_transitions():
    cfg = make_7d_cfg(learner_port=0)
    policy, algorithm, normalizer = build_actor_components(cfg)

    status_ep = free_endpoint()
    status_pub = ActorStatusPublisher(status_ep, rate_hz=5.0)

    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(status_ep)
    time.sleep(0.3)  # let the SUB subscription propagate (ZMQ slow-joiner)

    gw_ep = free_endpoint()
    # Episode 1 fires success at t=5 (-> PENDING_SUCCESS, then labeled success). Episode 2
    # has no success and truncates at 10 valid steps (-> NEEDS_LABEL).
    gw = FakeGateway(gw_ep, success_step=5, veto=False, veto_hold=2,
                     success_first_episode_only=True)
    gw.start()
    try:
        env = build_gateway_env(cfg, DummyClassifier(), endpoint=gw_ep, device="cpu",
                                max_valid_steps=10)
        act_with_policy(
            cfg, policy, algorithm, normalizer, env, "cpu",
            threading.Event(), Queue(), Queue(), Queue(),
            max_steps=25, status_pub=status_pub,
        )
        env.close()
    finally:
        gw.stop()

    time.sleep(0.1)
    msgs = []
    while True:
        try:
            msgs.append(unpack(sub.recv(flags=zmq.NOBLOCK)))  # msgpack, same as the relay
        except zmq.Again:
            break
    sub.close(linger=0)
    status_pub.close()

    assert msgs, "no status messages received"
    for m in msgs:
        _assert_schema(m)

    phases = [m["phase"] for m in msgs]
    assert PHASE_PENDING_SUCCESS in phases, f"PENDING_SUCCESS never published; saw {set(phases)}"
    assert PHASE_NEEDS_LABEL in phases, f"NEEDS_LABEL never published; saw {set(phases)}"
    assert PHASE_RESET in phases
    assert PHASE_RUNNING in phases

    # During PENDING_SUCCESS the veto deadline is a real epoch time in the near future.
    pend = [m for m in msgs if m["phase"] == PHASE_PENDING_SUCCESS]
    assert any(m["pending_success_deadline"] is not None for m in pend)
    for m in pend:
        if m["pending_success_deadline"] is not None:
            assert m["pending_success_deadline"] > time.time() - 60  # sane epoch seconds

    # reward_prob reached 1.0 at the classifier gate; grip_pos observed as a measured float.
    assert any(m["reward_prob"] == 1.0 for m in msgs), "classifier P=1 never reported"
    assert any(isinstance(m["grip_pos"], (int, float)) for m in msgs)
    # episode counter advanced across the two episodes.
    assert max(m["episode"] for m in msgs) >= 2
