"""M5 UI-core verify gates (ROS-free, Qt-free): the button policy + the two safety state
machines (structural labeling gate + §5 FP-veto countdown) + the status-relay contract.

These cover the DESIGN §8 M5 "logic" half; the Qt-offscreen construction + button->service
graph cycle is in ``test_ui_node.py`` and the console fallback in ``test_console.py``.
"""

import os
import sys

# The UI modules live in ros2/ (imported via PYTHONPATH on the robot PC).
_ROS2 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ros2"))
if _ROS2 not in sys.path:
    sys.path.insert(0, _ROS2)

import hil_ui_core as UC  # noqa: E402


# --------------------------------------------------------------------- #
# status-relay contract + StatusModel
# --------------------------------------------------------------------- #
def test_merge_status_folds_three_sources():
    m = UC.merge_status(
        gateway={"gateway_state": "POLICY", "mux_source": "POLICY", "engaged": False},
        eef={"state": "DISENGAGED", "reject_reason": "hold GELLO still",
             "sigma_min": 0.12, "joint_gap": [0.01, -0.03, 0.02]},
        actor={"episode": 4, "step": 120, "phase": "RUNNING", "reward_prob": 0.31,
               "grip_pos": 0.4, "actor_hz": 29.6,
               "learner": {"online_buf": 5000, "offline_buf": 21524,
                           "update_count": 88, "last_push_t": 0.0}})
    sm = UC.StatusModel(m)
    assert sm.gateway_state == "POLICY"
    assert sm.reject_reason == "hold GELLO still"
    assert abs(sm.joint_gap_max - 0.03) < 1e-9
    assert sm.episode == 4 and sm.step == 120
    assert abs(sm.reward_fraction() - 0.31) < 1e-9
    assert sm.learner["offline_buf"] == 21524
    # display strings never throw and carry the key facts.
    assert "reject: hold GELLO still" in sm.bridge_line()
    assert "episode 4" in sm.episode_line()
    assert "29.6 Hz" in sm.episode_line()
    assert "offline=21524" in sm.learner_line()


def test_status_model_tolerates_empty():
    sm = UC.StatusModel({})
    # no actor / no relay yet -> defaults, no exceptions.
    assert sm.gateway_state == "?"
    assert sm.reward_fraction() == 0.0
    assert "no relay" in sm.learner_line()
    assert sm.phase == UC.PH_IDLE


def test_bridge_line_shows_hold_hint_during_handover():
    sm = UC.StatusModel(UC.merge_status(
        gateway={"gateway_state": UC.GW_HANDOVER}, eef={"state": "DISENGAGED"}))
    assert "hold GELLO still" in sm.bridge_line()


# --------------------------------------------------------------------- #
# TAKE OVER / RETURN toggle
# --------------------------------------------------------------------- #
def _ctrl(gateway=None, actor=None, eef=None, now=1000.0):
    c = UC.UiController()
    c.ingest(UC.merge_status(gateway=gateway, eef=eef, actor=actor), now)
    return c


def test_take_over_enabled_only_in_policy():
    c = _ctrl(gateway={"gateway_state": "POLICY"}, actor={"phase": "RUNNING"})
    b = c.button_specs(1000.0)
    assert b["TAKE_OVER"].enabled and not b["RETURN"].enabled

    c = _ctrl(gateway={"gateway_state": "HUMAN"}, actor={"phase": "RUNNING"})
    b = c.button_specs(1000.0)
    assert not b["TAKE_OVER"].enabled and b["RETURN"].enabled
    assert b["TAKE_OVER"].service == UC.SVC_TAKE_OVER
    assert b["RETURN"].service == UC.SVC_RETURN


# --------------------------------------------------------------------- #
# structural labeling gate (verify: can't end an episode unlabeled)
# --------------------------------------------------------------------- #
def test_needs_label_blocks_take_over_until_labeled():
    # episode ended, classifier did NOT fire -> NEEDS_LABEL.
    c = _ctrl(gateway={"gateway_state": "POLICY"},
              actor={"episode": 7, "phase": UC.PH_NEEDS_LABEL})
    b = c.button_specs(1000.0)
    assert c.label_outstanding()
    assert not b["TAKE_OVER"].enabled
    assert "label" in b["TAKE_OVER"].hint.lower()
    # labeling buttons are enabled AND flagged required.
    assert b["FAILURE"].enabled and "REQUIRED" in b["FAILURE"].hint

    # operator submits a label -> gate clears optimistically (same episode).
    c.note_label_submitted()
    b = c.button_specs(1000.0)
    assert not c.label_outstanding()
    assert b["TAKE_OVER"].enabled


def test_pending_success_blocks_take_over_and_manual_labels():
    c = _ctrl(gateway={"gateway_state": "POLICY"},
              actor={"episode": 3, "phase": UC.PH_PENDING_SUCCESS,
                     "pending_success_deadline": 1003.0})
    b = c.button_specs(1000.0)
    assert not b["TAKE_OVER"].enabled
    assert not b["SUCCESS"].enabled  # veto path owns the outcome
    assert b["FP_VETO"].enabled


# --------------------------------------------------------------------- #
# §5 FP-veto 3-second countdown (pending-success hold, not a buffer edit)
# --------------------------------------------------------------------- #
def test_fp_veto_countdown_uses_actor_deadline():
    c = _ctrl(actor={"episode": 2, "phase": UC.PH_PENDING_SUCCESS,
                     "pending_success_deadline": 1003.0})
    assert abs(c.veto_countdown(1000.0) - 3.0) < 1e-9
    assert abs(c.veto_countdown(1002.4) - 0.6) < 1e-6
    assert c.veto_armed(1002.9)
    # window lapses -> not armed, and the button reads "window closed" (actor keeps reward=1).
    assert not c.veto_armed(1003.1)
    b = c.button_specs(1003.1)
    assert not b["FP_VETO"].enabled
    assert "closed" in b["FP_VETO"].label.lower()


def test_fp_veto_local_fallback_window_when_no_deadline():
    # actor omits pending_success_deadline -> UI-local VETO_WINDOW_S from first observation.
    c = UC.UiController()
    c.ingest(UC.merge_status(actor={"episode": 1, "phase": UC.PH_PENDING_SUCCESS}), 500.0)
    assert abs(c.veto_countdown(500.0) - UC.VETO_WINDOW_S) < 1e-9
    assert c.veto_armed(502.0)
    assert not c.veto_armed(503.5)


def test_fp_veto_submitted_disarms_within_window():
    c = _ctrl(actor={"episode": 9, "phase": UC.PH_PENDING_SUCCESS,
                     "pending_success_deadline": 1003.0})
    assert c.veto_armed(1001.0)
    c.note_veto_submitted()
    assert not c.veto_armed(1001.0)  # already sent this episode
    b = c.button_specs(1001.0)
    assert "sent" in b["FP_VETO"].label.lower()


def test_pending_since_resets_on_phase_exit():
    c = UC.UiController()
    c.ingest(UC.merge_status(actor={"episode": 1, "phase": UC.PH_PENDING_SUCCESS}), 10.0)
    assert c.veto_countdown(10.0) is not None
    c.ingest(UC.merge_status(actor={"episode": 1, "phase": UC.PH_RUNNING}), 12.0)
    assert c.veto_countdown(12.0) is None


# --------------------------------------------------------------------- #
# E-STOP always present + physical-primary messaging
# --------------------------------------------------------------------- #
def test_estop_always_enabled_with_physical_note():
    c = _ctrl(gateway={"gateway_state": "POLICY"}, actor={"phase": "RUNNING"})
    b = c.button_specs(1000.0)
    assert b["ESTOP"].enabled and b["ESTOP"].danger
    assert "physical" in b["ESTOP"].hint.lower()
    assert b["ESTOP"].service == UC.SVC_ESTOP
