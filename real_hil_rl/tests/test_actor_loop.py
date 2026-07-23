"""Forked actor rollout loop — the CONTRACTS §1.1/§1.2/§5 invariants, no gRPC/learner.

Drives ``act_with_policy`` with plain local queues over a scripted FakeGateway and inspects
the streamed transition batches directly.
"""

import threading
from queue import Queue

import numpy as np

from fake_gateway import POLICY_EXECUTED_ACTION, TELEOP_EXECUTED_ACTION, FakeGateway
from helpers import build_actor_components, drain_transitions, free_endpoint, make_7d_cfg

from realhil.run.actor import act_with_policy


def _run(gw_kwargs, max_steps, cfg_kwargs=None):
    cfg = make_7d_cfg(learner_port=0, **(cfg_kwargs or {}))
    policy, algorithm, normalizer = build_actor_components(cfg)
    ep = free_endpoint()
    tq, iq, pq = Queue(), Queue(), Queue()
    shutdown = threading.Event()
    with FakeGateway(ep, **gw_kwargs):
        from realhil.run.actor import build_gateway_env
        from helpers import DummyClassifier

        env = build_gateway_env(cfg, DummyClassifier(), endpoint=ep, device="cpu")
        act_with_policy(
            cfg, policy, algorithm, normalizer, env, "cpu",
            shutdown, pq, tq, iq, max_steps=max_steps,
        )
        env.close()
    return drain_transitions(tq), iq


def _rows(transitions):
    out = []
    for tr in transitions:
        act = tr["action"].squeeze(0).numpy().astype(np.float32)
        comp = tr.get("complementary_info") or {}
        interv = bool(comp.get("is_intervention", False))
        out.append((act, float(tr["reward"]), bool(tr["done"]), interv))
    return out


def _is(a, sentinel):
    return np.allclose(a, sentinel.astype(np.float32), atol=1e-5)


def test_executed_action_stored_for_policy_and_intervention_steps():
    # intervene 3-6 (valid), invalid 8-9 (dropped), success at 15 -> reward1 terminal at 18.
    transitions, _ = _run(
        dict(intervene_steps={3, 4, 5, 6}, invalid_steps={8, 9},
             success_step=15, veto=False, veto_hold=2),
        max_steps=18,
    )
    rows = _rows(transitions)

    # (1) THE v2 core invariant: EVERY stored action is the gateway's EXECUTED action
    #     (a sentinel), never the random commanded policy action — for policy steps too.
    for act, _r, _d, interv in rows:
        sentinel = TELEOP_EXECUTED_ACTION if interv else POLICY_EXECUTED_ACTION
        assert _is(act, sentinel), f"stored action {act} != executed {sentinel} (interv={interv})"

    # (2) step-validity masking: invalid ticks 8,9,16,17 never reach the buffer.
    #     Valid served ticks in [1..18] = {1..7,10..15,18} = 14.
    assert len(rows) == 14

    # (3) interventions flagged + stored as the teleop executed action.
    interv_rows = [r for r in rows if r[3]]
    assert len(interv_rows) == 4
    for act, _r, _d, _i in interv_rows:
        assert _is(act, TELEOP_EXECUTED_ACTION)

    # (4) terminal-sparse: exactly one reward==1, and it is the (single) done step.
    rewarded = [r for r in rows if r[1] == 1.0]
    done = [r for r in rows if r[2]]
    assert len(rewarded) == 1
    assert len(done) == 1 and done[0][1] == 1.0


def test_fail_closed_when_valid_step_has_null_executed_action():
    # Regression (review fix #2): a step_valid=True tick whose executed_action is None must
    # be DROPPED (fail-closed), never stored with the commanded action (§1.1). Steps 5,6 are
    # such contract-violating ticks; success at 12 ends the episode.
    transitions, _ = _run(
        dict(null_executed_valid_steps={5, 6}, success_step=12, veto=False, veto_hold=2),
        max_steps=15,
    )
    rows = _rows(transitions)
    # Every stored action is an executed sentinel; a leaked commanded action would fail this.
    for act, _r, _d, interv in rows:
        sentinel = TELEOP_EXECUTED_ACTION if interv else POLICY_EXECUTED_ACTION
        assert _is(act, sentinel), f"commanded action leaked into buffer: {act}"
    # ticks 5,6 (null executed) dropped; hold 13,14 dropped -> valid = {1,2,3,4,7,8,9,10,11,12,15} = 11.
    assert len(rows) == 11


def test_fault_midepisode_discards_whole_episode():
    # FAULT at tick 10, no success -> the whole episode is discarded (never streamed).
    transitions, _ = _run(dict(intervene_steps={3, 4}, fault_step=10), max_steps=15)
    assert transitions == []  # zero transitions from a FAULTed episode reach the learner


def test_pending_success_no_veto_streams_reward_one():
    transitions, _ = _run(dict(success_step=5, veto=False, veto_hold=2), max_steps=8)
    rows = _rows(transitions)
    assert any(r[1] == 1.0 and r[2] for r in rows)   # a reward-1 terminal exists
    assert sum(1 for r in rows if r[1] == 1.0) == 1


def test_pending_success_veto_streams_reward_zero():
    transitions, _ = _run(dict(success_step=5, veto=True, veto_hold=2), max_steps=8)
    rows = _rows(transitions)
    assert all(r[1] == 0.0 for r in rows)            # veto -> NO reward-1 anywhere
    assert any(r[2] for r in rows)                   # episode still terminated + streamed


def test_terminal_stored_even_when_resolution_step_is_invalid():
    # Regression (review fix #3): the success resolution arrives on a step_valid=false
    # (PAUSED) tick. The RewardClassifierWrapper must force step_valid=True on terminated so
    # the reward=1 terminal still reaches the buffer (episode must carry a success label).
    transitions, _ = _run(
        dict(success_step=5, veto=False, veto_hold=2, resolution_invalid=True),
        max_steps=8,
    )
    rows = _rows(transitions)
    assert any(r[1] == 1.0 and r[2] for r in rows), "reward=1 terminal lost on an invalid resolution step"
    assert sum(1 for r in rows if r[1] == 1.0) == 1
    # And the terminal action is still a valid executed sentinel (never the commanded action).
    for act, r, d, _i in rows:
        if d:
            assert _is(act, POLICY_EXECUTED_ACTION)


def test_freshness_and_duplicate_frames_never_stored():
    # freshness-fail at 5,6 and a duplicate (stale) frame at 8 must all be dropped.
    transitions, _ = _run(
        dict(freshness_fail_steps={5, 6}, duplicate_frame_steps={8},
             success_step=12, veto=False, veto_hold=2),
        max_steps=15,
    )
    rows = _rows(transitions)
    # All stored actions are executed sentinels (invalid/stale ticks would carry the random
    # commanded fallback and fail this check).
    for act, _r, _d, interv in rows:
        sentinel = TELEOP_EXECUTED_ACTION if interv else POLICY_EXECUTED_ACTION
        assert _is(act, sentinel)
    # ticks 5,6 (freshness) and 8 (stale frame) dropped; hold 13,14 dropped.
    # valid in [1..15] = {1,2,3,4,7,9,10,11,12,15} = 10.
    assert len(rows) == 10
