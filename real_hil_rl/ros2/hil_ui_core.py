"""hil_ui_core — ROS-free / Qt-free heart of the M5 intervention UI (DESIGN §6, §5).

Everything the UI decides that does NOT require rclpy or PyQt5 lives here so it is
unit-testable without a ROS graph or an X server:

  * the **gateway service surface** the UI drives (CONTRACTS §5 / M4's ``hil_gateway`` node)
    — the UI calls ONLY these, never a bridge service directly;
  * ``merge_status`` — the status-relay contract (see ``hil_status_relay_node``): fold the
    three status sources (gateway ``~/state``, bridge ``~/eef/state``, actor stats) into one
    dict the UI renders;
  * ``StatusModel`` — parse a merged status dict into typed fields + display strings
    (gateway state, live engage/reject reason, episode/step, reward-prob, actor Hz, learner);
  * ``UiController`` — the button enable/label/hint policy + the two safety-critical state
    machines: structural episode-labeling gating (can't leave an episode unlabeled when the
    classifier did NOT fire) and the §5 PENDING_SUCCESS 3-second FP-veto countdown
    (hold-before-stream — the UI only relays the veto click, it never edits a buffer).

Both the PyQt5 node (``hil_ui_node``) and the headless console (``hil_console``) build on
this so their behavior is identical and both are covered by ``tests/test_ui_core.py``.

py3.10-compatible syntax (robot PC may be Humble/py3.10): ``from __future__ import
annotations`` + no match/3.11-only features.
"""

from __future__ import annotations

# ==================================================================== #
# Gateway service surface (M4's hil_gateway node; CONTRACTS §5).
# The UI calls ONLY these std_srvs/Trigger services. Fully-qualified names
# (the node is named ``hil_gateway`` and declares the services under ``~/``).
# ==================================================================== #
GATEWAY_NODE = "hil_gateway"

SVC_TAKE_OVER = "/hil_gateway/take_over"
SVC_RETURN = "/hil_gateway/return"
SVC_SUCCESS = "/hil_gateway/success"
SVC_FAILURE = "/hil_gateway/failure"
SVC_RERECORD = "/hil_gateway/rerecord"
SVC_FP_VETO = "/hil_gateway/fp_veto"
# NOT YET EXPOSED by M4 (gateway follow-up, see module notes + handoff). The UI wires it
# so it lights up automatically once the gateway adds a software-stop Trigger; until then
# the button degrades to "unavailable — use the physical UR e-stop".
SVC_ESTOP = "/hil_gateway/estop"

# The status sources the relay consumes + the topic the UI subscribes to.
TOPIC_GATEWAY_STATE = "/hil_gateway/state"           # M4, std_msgs/String JSON, 5 Hz
TOPIC_BRIDGE_EEF_STATE = "/gello_ur_bridge/eef/state"  # gello bridge, String JSON (telemetry)
TOPIC_HIL_STATUS = "/hil_status"                      # relay output the UI subscribes to
# The actor (M3) is a py3.12 NON-ROS process: it speaks ZMQ, not rclpy. Its per-step stats
# arrive on a ZMQ PUB status socket the relay SUBs (msgpack, the frozen CONTRACTS §3 wire
# codec) — NOT a ROS topic. localhost because actor + relay are co-located on the robot PC.
ACTOR_STATUS_ZMQ_ENDPOINT = "tcp://127.0.0.1:5558"

# §5 FP-veto window.
VETO_WINDOW_S = 3.0

# Actor episode phase (published in the actor-stats contract; drives UI gating).
PH_IDLE = "IDLE"                     # no actor / unknown
PH_RUNNING = "RUNNING"               # episode in progress
PH_PENDING_SUCCESS = "PENDING_SUCCESS"  # classifier fired -> §5 veto hold
PH_NEEDS_LABEL = "NEEDS_LABEL"       # episode ended, classifier did NOT fire -> must label
PH_RESET = "RESET"                   # reset protocol running
PH_FAULT = "FAULT"                   # episode discarded

# Gateway arbiter states (CONTRACTS §3).
GW_POLICY = "POLICY"
GW_HUMAN = "HUMAN"
GW_HANDOVER = "HANDOVER"
GW_HANDBACK = "HANDBACK"
GW_PAUSED = "PAUSED"
GW_FAULT = "FAULT"


# ==================================================================== #
# status-relay contract
# ==================================================================== #
def merge_status(gateway=None, eef=None, actor=None):
    """Fold the three status sources into ONE dict (the ``/hil_status`` payload).

    This is the canonical status-relay contract, produced by ``hil_status_relay_node`` and
    consumed by :class:`StatusModel`. Each input is the already-parsed JSON dict from its
    topic (or ``None`` if not yet received):

      * ``gateway``  = M4 ``/hil_gateway/state``  : ``{gateway_state, mux_source, engaged}``
      * ``eef``      = gello ``/gello_ur_bridge/eef/state`` : ``{state, reject_reason,
        sigma_min, gamma, joint_gap, ...}`` — surfaces the live "hold GELLO still…" reason
        that M4's ``~/state`` does NOT currently republish (gateway follow-up).
      * ``actor``    = ``/hil_actor_stats`` (TODO M3): ``{episode, step, phase, reward_prob,
        grip_pos, actor_hz, pending_success_deadline, learner{online_buf, offline_buf,
        update_count, last_push_t}}``.
    """
    g = dict(gateway or {})
    e = dict(eef or {})
    a = dict(actor or {})
    out = {
        "gateway_state": g.get("gateway_state"),
        "mux_source": g.get("mux_source"),
        "engaged": bool(g.get("engaged", False)),
        "eef": {
            "state": e.get("state"),
            "reject_reason": e.get("reject_reason"),
            "sigma_min": e.get("sigma_min"),
            "gamma": e.get("gamma"),
            "joint_gap": e.get("joint_gap"),
        },
        "actor": {
            "episode": a.get("episode"),
            "step": a.get("step"),
            "phase": a.get("phase"),
            "reward_prob": a.get("reward_prob"),
            "grip_pos": a.get("grip_pos"),
            "actor_hz": a.get("actor_hz"),
            "pending_success_deadline": a.get("pending_success_deadline"),
            "learner": dict(a.get("learner") or {}),
        },
    }
    return out


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _joint_gap_max(gap):
    if not isinstance(gap, (list, tuple)) or not gap:
        return None
    try:
        return max(abs(float(v)) for v in gap)
    except (TypeError, ValueError):
        return None


class StatusModel:
    """Typed view over a merged ``/hil_status`` dict + formatted display strings.

    Tolerant of partial/missing fields (early boot, no actor yet): every accessor has a
    sane default so the UI never throws on a half-populated status.
    """

    def __init__(self, merged=None):
        self.update(merged or {})

    def update(self, merged):
        m = merged or {}
        self.raw = m
        self.gateway_state = m.get("gateway_state") or "?"
        self.mux_source = m.get("mux_source") or "?"
        self.engaged = bool(m.get("engaged", False))

        eef = dict(m.get("eef") or {})
        self.eef_state = eef.get("state")
        self.reject_reason = eef.get("reject_reason")
        self.sigma_min = _num(eef.get("sigma_min"))
        self.gamma = _num(eef.get("gamma"))
        self.joint_gap_max = _joint_gap_max(eef.get("joint_gap"))

        act = dict(m.get("actor") or {})
        self.episode = act.get("episode")
        self.step = act.get("step")
        self.phase = act.get("phase") or PH_IDLE
        self.reward_prob = _num(act.get("reward_prob"))
        self.grip_pos = _num(act.get("grip_pos"))
        self.actor_hz = _num(act.get("actor_hz"))
        self.pending_success_deadline = _num(act.get("pending_success_deadline"))
        self.learner = dict(act.get("learner") or {})

    # ---- display helpers ------------------------------------------------ #
    def gateway_line(self):
        s = "gateway: %s  mux=%s  %s" % (
            self.gateway_state, self.mux_source,
            "ENGAGED" if self.engaged else "disengaged")
        return s

    def bridge_line(self):
        """Engage state + the LIVE reject reason during gate retries (§3.4)."""
        st = self.eef_state or "-"
        if self.reject_reason:
            extra = "  reject: %s" % self.reject_reason
        elif self.eef_state == "ENGAGED":
            extra = "  (clutch live)"
        elif self.gateway_state == GW_HANDOVER:
            extra = "  hold GELLO still…"
        else:
            extra = ""
        parts = ["bridge: %s%s" % (st, extra)]
        if self.sigma_min is not None:
            parts.append("sigma_min=%.3f" % self.sigma_min)
        return "  ".join(parts)

    def episode_line(self):
        ep = "-" if self.episode is None else str(self.episode)
        stp = "-" if self.step is None else str(self.step)
        hz = "-" if self.actor_hz is None else ("%.1f" % self.actor_hz)
        return "episode %s  step %s  actor %s Hz  [%s]" % (ep, stp, hz, self.phase)

    def reward_fraction(self):
        """[0,1] for the reward-probability bar (0 when unknown)."""
        if self.reward_prob is None:
            return 0.0
        return max(0.0, min(1.0, self.reward_prob))

    def reward_line(self):
        if self.reward_prob is None:
            return "reward P: --"
        gp = "" if self.grip_pos is None else ("  grip=%.2f" % self.grip_pos)
        # AND-gate (§5): success needs P>0.7 AND grip_pos<0.20.
        andgate = ""
        if self.reward_prob is not None and self.grip_pos is not None:
            andgate = "  AND-gate: %s" % (
                "PASS" if (self.reward_prob > 0.7 and self.grip_pos < 0.20) else "no")
        return "reward P: %.2f%s%s" % (self.reward_prob, gp, andgate)

    def learner_line(self):
        L = self.learner
        if not L:
            return "learner: (no relay)"
        return ("learner: online=%s offline=%s updates=%s last_push=%s" % (
            L.get("online_buf", "-"), L.get("offline_buf", "-"),
            L.get("update_count", "-"), _fmt_age(L.get("last_push_t"))))


def _fmt_age(t):
    v = _num(t)
    if v is None:
        return "-"
    import time as _t
    dt = _t.time() - v
    if dt < 0 or dt > 1e6:
        return "-"
    return "%.1fs ago" % dt


# ==================================================================== #
# UiController — button policy + labeling gate + FP-veto countdown
# ==================================================================== #
class ButtonSpec:
    """Enable/label/hint policy for one control, resolved from the current status.

    Qt / console layers still overlay their own service-readiness state on top (a service
    that is not up yet is disabled regardless of ``enabled`` here); this object only carries
    the WINDOW-LEVEL policy (§6 gating), matching gello ``_TriggerServiceButton.update(gate,
    gate_hint)``.
    """

    def __init__(self, enabled, label, hint=None, service=None, danger=False):
        self.enabled = bool(enabled)
        self.label = label
        self.hint = hint
        self.service = service
        self.danger = bool(danger)

    def __repr__(self):
        return "ButtonSpec(%r, enabled=%r, hint=%r)" % (self.label, self.enabled, self.hint)


class UiController:
    """Pure state machine driving the UI's buttons from status + local click acks.

    Feed status via :meth:`ingest`; read :meth:`button_specs` each refresh tick. The two
    safety machines:

      * **structural labeling gate** — while the actor phase is ``NEEDS_LABEL`` (episode
        ended and the classifier did NOT fire) TAKE OVER is blocked until SUCCESS / FAILURE /
        RERECORD is submitted, so an episode can never be left unlabeled before the next one
        (DESIGN §6, reuses policy_run_gui's "can't leave a take unlabeled");
      * **PENDING_SUCCESS veto** (§5) — while phase is ``PENDING_SUCCESS`` a 3 s countdown
        arms FP-VETO; clicking it fires ``~/fp_veto`` (actor streams reward=0 + FP label);
        letting it lapse means the actor times out and streams reward=1. Hold-before-stream:
        the UI only relays the click, never edits a buffer.
    """

    def __init__(self, veto_window_s=VETO_WINDOW_S):
        self.veto_window_s = float(veto_window_s)
        self.status = StatusModel({})
        self._labeled_episode = None      # episode number we've already labeled (optimistic)
        self._veto_submitted_episode = None
        self._pending_since = None        # local fallback timer start (epoch secs)
        self._last_phase = PH_IDLE

    # -- ingest ----------------------------------------------------------- #
    def ingest(self, merged, now):
        self.status.update(merged)
        phase = self.status.phase
        # track entry into PENDING_SUCCESS for the local-fallback countdown.
        if phase == PH_PENDING_SUCCESS and self._last_phase != PH_PENDING_SUCCESS:
            self._pending_since = now
        if phase != PH_PENDING_SUCCESS:
            self._pending_since = None
        self._last_phase = phase

    # -- click acknowledgements ------------------------------------------- #
    # ``episode`` is snapshotted by the caller AT CLICK time and applied here on the
    # service SUCCESS, so a deferred async callback can't misattribute the ack to a newer
    # episode that arrived meanwhile. Defaults to the current status episode for callers
    # (and unit tests) that ack synchronously.
    def note_label_submitted(self, episode=None):
        self._labeled_episode = self.status.episode if episode is None else episode

    def note_veto_submitted(self, episode=None):
        self._veto_submitted_episode = (self.status.episode if episode is None
                                        else episode)

    # -- derived gate predicates ------------------------------------------ #
    def label_outstanding(self):
        """True when the current episode ended un-fired and is not yet labeled."""
        if self.status.phase != PH_NEEDS_LABEL:
            return False
        return self.status.episode != self._labeled_episode

    def veto_deadline(self):
        """Epoch-secs deadline for the FP-veto window, or None if not pending.

        Prefers the actor-published ``pending_success_deadline`` (authoritative — the actor
        owns the real hold); falls back to a UI-local ``VETO_WINDOW_S`` from first observing
        PENDING_SUCCESS so the countdown is robust even if the actor omits the field.
        """
        if self.status.phase != PH_PENDING_SUCCESS:
            return None
        if self.status.pending_success_deadline is not None:
            return self.status.pending_success_deadline
        if self._pending_since is not None:
            return self._pending_since + self.veto_window_s
        return None

    def veto_countdown(self, now):
        """Seconds remaining in the FP-veto window (>=0), or None if not pending."""
        dl = self.veto_deadline()
        if dl is None:
            return None
        return max(0.0, dl - now)

    def veto_armed(self, now):
        """True while FP-VETO should be clickable (pending + time left + not already sent)."""
        cd = self.veto_countdown(now)
        if cd is None or cd <= 0.0:
            return False
        return self.status.episode != self._veto_submitted_episode

    # -- the full button policy ------------------------------------------- #
    def button_specs(self, now):
        """Return {key: ButtonSpec} for TAKE_OVER, RETURN, SUCCESS, FAILURE, RERECORD,
        FP_VETO, ESTOP given the current status + local acks."""
        gw = self.status.gateway_state
        phase = self.status.phase
        outstanding = self.label_outstanding()
        pending = phase == PH_PENDING_SUCCESS

        specs = {}

        # --- TAKE OVER / RETURN toggle -----------------------------------
        if outstanding:
            to_hint = "label the episode first"
        elif pending:
            to_hint = "resolve SUCCESS/veto first"
        elif gw != GW_POLICY:
            to_hint = "gateway is %s" % gw
        else:
            to_hint = None
        specs["TAKE_OVER"] = ButtonSpec(
            enabled=(gw == GW_POLICY and not outstanding and not pending),
            label="TAKE OVER", hint=to_hint, service=SVC_TAKE_OVER, danger=False)

        specs["RETURN"] = ButtonSpec(
            enabled=(gw == GW_HUMAN),
            label="RETURN TO POLICY",
            hint=(None if gw == GW_HUMAN else "only while HUMAN (now %s)" % gw),
            service=SVC_RETURN, danger=False)

        # --- episode labeling --------------------------------------------
        # Manual labels are live during a running/human episode (early terminate) and are
        # REQUIRED while NEEDS_LABEL; disabled during a pending-success veto (the veto path
        # owns the outcome) and during reset/handover/paused/fault.
        label_ok = phase in (PH_RUNNING, PH_NEEDS_LABEL) or gw == GW_HUMAN
        label_ok = label_ok and not pending
        lbl_hint = None
        if not label_ok:
            lbl_hint = ("veto in progress" if pending else "no active episode")
        elif outstanding:
            lbl_hint = "REQUIRED — episode unlabeled"
        for key, name, svc in (("SUCCESS", "SUCCESS", SVC_SUCCESS),
                               ("FAILURE", "FAILURE", SVC_FAILURE),
                               ("RERECORD", "RERECORD", SVC_RERECORD)):
            specs[key] = ButtonSpec(enabled=label_ok, label=name, hint=lbl_hint,
                                    service=svc, danger=False)

        # --- FP-VETO (§5 countdown) --------------------------------------
        if pending:
            cd = self.veto_countdown(now)
            armed = self.veto_armed(now)
            if armed:
                lab = "FP-VETO  (%.1fs)" % (cd if cd is not None else 0.0)
                hint = None
            elif self.status.episode == self._veto_submitted_episode:
                lab = "FP-VETO (sent)"
                hint = "veto sent"
            else:
                lab = "FP-VETO (window closed)"
                hint = "success will be kept"
            specs["FP_VETO"] = ButtonSpec(enabled=armed, label=lab, hint=hint,
                                          service=SVC_FP_VETO, danger=True)
        else:
            specs["FP_VETO"] = ButtonSpec(
                enabled=False, label="FP-VETO",
                hint="only during SUCCESS? hold", service=SVC_FP_VETO, danger=True)

        # --- E-STOP (software) -------------------------------------------
        # Always visible/enabled at the policy level; the Qt/console layer overlays service
        # readiness and shows the "no gateway svc — use physical" note when ~/estop is absent
        # (M4 has not exposed it yet — documented gap).
        specs["ESTOP"] = ButtonSpec(enabled=True, label="E-STOP (software)",
                                    hint="physical UR e-stop is always primary",
                                    service=SVC_ESTOP, danger=True)
        return specs
