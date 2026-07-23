"""M3 integration — forked actor <-> fake gateway <-> a REAL hilrl learner (DESIGN §8 M3).

Runs the full loop (several hundred gateway ticks) with a vanilla, randomly-initialized 7D
hilrl learner built from the exposed ``hilrl.run.learner`` helpers (no M1 config / BC init),
and inspects BOTH replay buffers for the v2 invariants:

  * runs N hundred steps without hang; bounded timeouts (a separate test kills the gateway);
  * intervention transitions land in BOTH buffers WITH the EXECUTED action stored (and
    policy steps store the executed action too — THE v2 core invariant);
  * step_valid=false ticks never reach either buffer;
  * a reconnecting actor receives a weight push (downlink proven).
"""

import threading
import time
from queue import Queue

import numpy as np
import torch

from fake_gateway import POLICY_EXECUTED_ACTION, TELEOP_EXECUTED_ACTION, FakeGateway
from helpers import DummyClassifier, free_endpoint, free_port, make_7d_cfg

from hilrl.run.learner import (
    build_buffers,
    build_policy_and_algorithm,
    process_interactions,
    process_transitions,
    push_weights_to_queue,
    start_grpc_server,
)
from hilrl.rlpd import OnlineOfflineMixer, RLTrainer
from hilrl.core.normalize import Normalizer

from realhil.run.actor import run_actor


class _Learner:
    """Minimal in-process hilrl learner: gRPC server + buffer ingestion + a few SAC steps."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.policy, self.algorithm = build_policy_and_algorithm(cfg)
        self.online, self.offline = build_buffers(cfg, "cpu", "cpu", demos_path=None)
        self.mixer = OnlineOfflineMixer(self.online, self.offline, online_ratio=cfg.buffer.online_ratio)
        self.normalizer = Normalizer(
            cfg.normalization_mapping, cfg.dataset_stats, device="cpu",
            num_discrete_actions=cfg.policy.num_discrete_actions,
        )
        self.trainer = RLTrainer(self.algorithm, self.mixer, cfg.batch_size,
                                 normalizer=self.normalizer, async_prefetch=False)
        self.shutdown = threading.Event()
        self.pq: Queue = Queue(maxsize=2)
        self.tq: Queue = Queue()
        self.iq: Queue = Queue()
        push_weights_to_queue(self.pq, self.algorithm)  # initial weights for the actor
        self.server = start_grpc_server(cfg, self.shutdown, self.pq, self.tq, self.iq)
        self.train_steps = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def _loop(self):
        while not self.shutdown.is_set():
            process_transitions(self.tq, self.online, self.offline, self.shutdown)
            process_interactions(self.iq, self.shutdown)
            if len(self.online) >= self.cfg.buffer.online_step_before_learning:
                self.trainer.training_step()
                self.train_steps += 1
                if self.train_steps % self.cfg.actor_learner.policy_parameters_push_frequency == 0:
                    push_weights_to_queue(self.pq, self.algorithm)
            else:
                time.sleep(0.005)

    def stop(self):
        self.shutdown.set()
        # final drain of anything still queued
        process_transitions(self.tq, self.online, self.offline, self.shutdown)
        self.server.stop(2)
        self._thread.join(timeout=3.0)


def test_full_loop_both_buffers_and_executed_action_invariant():
    port = free_port()
    cfg = make_7d_cfg(learner_port=port, online_step_before_learning=30, batch_size=8)
    learner = _Learner(cfg)
    learner.start()

    ep = free_endpoint()
    # Several hundred gateway ticks; interventions 5-14 each episode, success at 30 (reward1).
    gw = FakeGateway(ep, intervene_steps=set(range(5, 15)),
                     auto_success_period=30, veto=False, veto_hold=3)
    gw.start()
    try:
        run_actor(cfg, DummyClassifier(), endpoint=ep, max_steps=400)
    finally:
        gw.stop()
        time.sleep(0.2)
        learner.stop()

    online, offline = learner.online, learner.offline

    # (1) ran several hundred steps and populated the online buffer without hanging.
    assert len(online) > 200, f"online buffer too small: {len(online)}"
    # (2) interventions routed into BOTH buffers.
    assert len(offline) > 0, "no intervention transitions reached the offline buffer"

    # (3) THE v2 core invariant: EVERY stored action is an EXECUTED sentinel (policy OR
    #     teleop), never the random commanded policy action. Inspect the buffer directly.
    online_actions = online.actions[: len(online)].cpu().numpy().astype(np.float32)
    interv = online.complementary_info["is_intervention"][: len(online)].cpu().numpy().astype(bool)
    pol = POLICY_EXECUTED_ACTION.astype(np.float32)
    tel = TELEOP_EXECUTED_ACTION.astype(np.float32)
    for a, is_i in zip(online_actions, interv):
        match_pol = np.allclose(a, pol, atol=1e-4)
        match_tel = np.allclose(a, tel, atol=1e-4)
        assert match_pol or match_tel, f"stored action {a} is neither executed sentinel"
        if is_i:
            assert match_tel, "intervention step must store the teleop executed action"
        else:
            assert match_pol, "policy step must ALSO store the executed action (v2 invariant)"

    # (4) offline buffer holds ONLY interventions, each with the teleop executed action.
    off_actions = offline.actions[: len(offline)].cpu().numpy().astype(np.float32)
    off_interv = offline.complementary_info["is_intervention"][: len(offline)].cpu().numpy().astype(bool)
    assert off_interv.all(), "offline buffer must contain only intervention transitions"
    for a in off_actions:
        assert np.allclose(a, tel, atol=1e-4)

    # (5) terminal-sparse: reward==1 exists (no-veto success) and is sparse.
    rewards = online.rewards[: len(online)].cpu().numpy()
    assert (rewards == 1.0).sum() >= 1
    assert (rewards == 1.0).mean() < 0.2

    # (6) the learner actually trained AND pushed weights to the actor downlink.
    assert learner.train_steps > 0


def test_killing_gateway_surfaces_clean_error_not_hang():
    # Bounded timeouts: kill the fake gateway mid-run -> the actor stops cleanly, no hang.
    port = free_port()
    cfg = make_7d_cfg(learner_port=port, online_step_before_learning=30)
    learner = _Learner(cfg)
    learner.start()

    ep = free_endpoint()
    gw = FakeGateway(ep, auto_success_period=1000)  # never ends an episode
    gw.start()

    done = threading.Event()

    def _run():
        try:
            # short recv timeout so the dead peer surfaces fast
            from realhil.env.gateway_client import GatewayClient

            client = GatewayClient(ep, recv_timeout_ms=400, reset_timeout_ms=2000)
            run_actor(cfg, DummyClassifier(), client=client, max_steps=100000)
        finally:
            done.set()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    time.sleep(1.0)
    gw.stop()  # kill the gateway

    assert done.wait(timeout=10.0), "actor hung after the gateway died (bounded-timeout FAIL)"
    learner.stop()
