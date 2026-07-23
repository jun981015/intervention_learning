"""gateway_core — ROS-free heart of the HIL gateway (DESIGN §3.3/§3.4/§3.8/§4.1).

Everything the gateway does that does NOT require rclpy lives here so it is unit-testable
without a ROS graph (msgpack + pyzmq + numpy + realhil.kinematics only):

  * the ZMQ REP server on a DEDICATED OS thread serving an ATOMIC obs snapshot
    (CONTRACTS §4.1 threading model — the REP handler never touches rclpy);
  * the arbiter state machine POLICY -> HANDOVER -> HUMAN -> HANDBACK -> POLICY (+ PAUSED,
    FAULT) driven from its OWN thread, calling injected bridge-service callables so a slow
    service never blocks the 30 Hz publish timer;
  * policy-leader synthesis: 7D EE-delta -> governor clamp -> branch-locked IK -> per-joint
    step clamp -> held joint target (re-published by the node timer between actor steps);
  * gripper mux state (§3.8) and joint mux state;
  * safety clamps: EE workspace box, max-deviation-from-live, per-joint envelope x1.2;
  * executed_action = FK-achieved 7D delta between consecutive served obs (§1.1), every
    tick, POLICY and HUMAN alike;
  * per-sensor freshness guard + master-clock (cam1 frame_id) REQ parking (§4).

The rclpy node (``hil_gateway_node``) is a thin wiring layer: it pushes sensor data in
(``set_robot_joints``/``set_camera``/``set_eef_state``/``set_human_*``), pulls the held
mux outputs out each timer tick (``publish_tick``), and provides the two output callables
(publish joint target, publish gripper target) + the bridge-service callable.

py3.10-compatible syntax (robot PC may be Humble/py3.10) — ``from __future__ import
annotations`` + no match/3.11-only features.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import zmq

# The wire codec is the single source of truth (CONTRACTS §3): import it from the actor
# client so the gateway and actor agree byte-for-byte.
from realhil.env.gateway_client import pack, unpack
from realhil.kinematics import BranchLockedIK, executed_delta, fk

# Arbiter states (CONTRACTS §3 gateway_state enum).
POLICY = "POLICY"
HANDOVER = "HANDOVER"
HUMAN = "HUMAN"
HANDBACK = "HANDBACK"
PAUSED = "PAUSED"
FAULT = "FAULT"

# Ticks flagged invalid (dropped by the actor, CONTRACTS §1.2). Only POLICY and HUMAN
# produce buffer-eligible transitions.
_VALID_STATES = (POLICY, HUMAN)

# Mux sources.
SRC_POLICY = "POLICY"
SRC_HUMAN = "HUMAN"

# Gripper class -> width percent (0=close, 1=stay, 2=open), §3.8.
_GRIP_CLOSE, _GRIP_STAY, _GRIP_OPEN = 0, 1, 2


class GatewayCore:
    def __init__(
        self,
        *,
        bridge_call,
        step_size: float = 0.05,
        rot_step_size: float = 0.12,
        v_max_policy: float = 0.08,
        w_max_policy: float = 0.12,
        control_hz: int = 30,
        frame_wait_ms: float = 40.0,
        freshness_skew_ms: float = 50.0,
        freshness_age_ms: float = 100.0,
        freshness_fault_n: int = 10,
        max_deviation_rad: float = 0.5,
        joint_envelope=None,           # (lo[6], hi[6]) dataset envelope, clamped x1.2
        end_effector_bounds=None,      # {"low":[x,y,z], "high":[x,y,z]} workspace box
        resume_align_tol: float = 0.08,
        engage_retry_hz: float = 5.0,
        fixed_reset_joint_positions=None,
        zmq_endpoint: str = "tcp://127.0.0.1:5557",
        ik=None,
        ik_max_joint_step_rad: float = 0.12,
        grip_move_thresh: float = 0.05,   # |Δgrip_pos| over an obs pair -> open/close (W1)
        grip_open_is_low: bool = True,    # dataset convention: small grip_pos == open (§5)
        reset_settle_tol_rad: float = 0.05,  # glide-window exit tolerance (S4)
        reset_settle_timeout_s: float = 5.0,
        clock=time.time,
    ):
        self.bridge_call = bridge_call            # (name:str) -> bool
        self.step_size = float(step_size)
        self.rot_step_size = float(rot_step_size)
        self.v_max_policy = float(v_max_policy)
        self.w_max_policy = float(w_max_policy)
        self.control_hz = int(control_hz)
        self.frame_wait_ms = float(frame_wait_ms)
        self.freshness_skew_ms = float(freshness_skew_ms)
        self.freshness_age_ms = float(freshness_age_ms)
        self.freshness_fault_n = int(freshness_fault_n)
        self.max_deviation_rad = float(max_deviation_rad)
        self.resume_align_tol = float(resume_align_tol)
        self.engage_retry_hz = float(engage_retry_hz)
        self.zmq_endpoint = zmq_endpoint
        self.grip_move_thresh = float(grip_move_thresh)
        self.grip_open_is_low = bool(grip_open_is_low)
        self.reset_settle_tol_rad = float(reset_settle_tol_rad)
        self.reset_settle_timeout_s = float(reset_settle_timeout_s)
        self._clock = clock

        self._env_lo = self._env_hi = None
        if joint_envelope is not None:
            lo, hi = joint_envelope
            lo = np.asarray(lo, float).reshape(6)
            hi = np.asarray(hi, float).reshape(6)
            mid = 0.5 * (lo + hi)
            half = 0.6 * (hi - lo)  # x1.2 total width
            self._env_lo, self._env_hi = mid - half, mid + half
        self._ee_low = self._ee_high = None
        if end_effector_bounds:
            self._ee_low = np.asarray(end_effector_bounds["low"], float).reshape(3)
            self._ee_high = np.asarray(end_effector_bounds["high"], float).reshape(3)

        self._reset_q = (None if fixed_reset_joint_positions is None
                         else np.asarray(fixed_reset_joint_positions, float).reshape(6))

        self.ik = ik if ik is not None else BranchLockedIK(
            max_joint_step_rad=float(ik_max_joint_step_rad))

        # ---- shared state (guarded by _lock) ----
        self._lock = threading.RLock()
        self.state = POLICY
        self.mux_source = SRC_POLICY
        self._obs_snapshot = None          # immutable dict, swapped atomically
        self._eef_state = {"state": "DISENGAGED"}
        self._human_joints = None          # np(6,) latest /gello/joint_states_human
        self._human_gripper = None         # float latest human gripper target
        self._robot_joints = None          # np(6,) latest /joint_states (actual)
        self._robot_joints_t = 0.0
        self._measured_grip = None         # float 0..1 measured robotiq position (W4)
        self._events = self._empty_events()

        # policy drive integration state
        self._q_cmd = None                 # last commanded joints (held target)
        self._p_cmd = None                 # commanded TCP position
        self._R_cmd = None                 # commanded TCP rotation
        self._gripper_class = _GRIP_STAY
        self._gripper_pct = 0.0            # current commanded width percent
        self._gripper_active = False       # gate the gripper MUX until a real command (W3)

        # master clock / executed_action bookkeeping
        self._last_served_frame_id = -1
        self._q_obs_prev = None            # joints of the previously served obs
        self._grip_obs_prev = None         # measured grip_pos of the previously served obs
        self._fresh_fail_streak = 0

        # reset-glide window: while active, all steps are step_valid=false (S4/§6)
        self._glide_goal = None
        self._glide_deadline = 0.0

        # pending-success hold (§5) is actor-side; gateway just reflects events.
        self._pending_take_over = False
        self._pending_return = False
        self._pending_estop = False
        self._last_error = None
        self._pending_reset = threading.Event()
        self._reset_done = threading.Event()

        # threads
        self._ctx = zmq.Context.instance()
        self._rep = None
        self._stop = threading.Event()
        self._zmq_thread = None
        self._arb_thread = None

        # diagnostics
        self.rep_latencies_ns = []          # optional latency log (bounded)
        self._log_latency = False
        self.commanded_executed_gap = []    # p95 telemetry (§7)

    # ================================================================== #
    # lifecycle
    # ================================================================== #
    def start(self, log_latency: bool = False, bind: bool = True) -> None:
        self._log_latency = bool(log_latency)
        if bind:
            self._rep = self._ctx.socket(zmq.REP)
            self._rep.setsockopt(zmq.LINGER, 0)
            self._rep.setsockopt(zmq.RCVTIMEO, 200)
            self._rep.bind(self.zmq_endpoint)
            self._zmq_thread = threading.Thread(target=self._serve_zmq, name="gw-zmq", daemon=True)
            self._zmq_thread.start()
        self._arb_thread = threading.Thread(target=self._arbiter_loop, name="gw-arbiter", daemon=True)
        self._arb_thread.start()

    def stop(self) -> None:
        self._stop.set()
        for th in (self._zmq_thread, self._arb_thread):
            if th is not None:
                th.join(timeout=2.0)
        if self._rep is not None:
            try:
                self._rep.close(linger=0)
            except Exception:
                pass
        self._rep = None

    # ================================================================== #
    # sensor ingress (called by the rclpy node's subscription callbacks)
    # ================================================================== #
    def set_camera(self, idx: int, jpeg: bytes, frame_id: int, stamp: float) -> None:
        """cam1 (idx==1) frame_id is the MASTER CLOCK. Rebuilds the atomic snapshot."""
        with self._lock:
            snap = dict(self._obs_snapshot) if self._obs_snapshot else {}
            snap["cam%d_jpeg" % idx] = jpeg
            snap["t_cam%d" % idx] = float(stamp)
            if idx == 1:
                snap["frame_id"] = int(frame_id)
            # carry joints/state
            if self._robot_joints is not None:
                snap["state"] = self._state_vec()
                snap["t_joints"] = self._robot_joints_t
            self._obs_snapshot = snap

    def set_robot_joints(self, q, stamp: float) -> None:
        with self._lock:
            self._robot_joints = np.asarray(q, float).reshape(6)
            self._robot_joints_t = float(stamp)
            if self._obs_snapshot is not None:
                snap = dict(self._obs_snapshot)
                snap["state"] = self._state_vec()
                snap["t_joints"] = self._robot_joints_t
                self._obs_snapshot = snap

    def set_eef_state(self, eef_json: dict) -> None:
        with self._lock:
            self._eef_state = dict(eef_json or {})

    def set_human_joints(self, q) -> None:
        with self._lock:
            self._human_joints = np.asarray(q, float).reshape(6)

    def set_human_gripper(self, pct: float) -> None:
        with self._lock:
            self._human_gripper = float(pct)

    def set_gripper_position(self, pct: float) -> None:
        """MEASURED robotiq position (0..100 percent) -> state[6] fraction 0..1 (W4/§5).

        Feeds the success AND-gate (``grip_pos < 0.20``); it MUST be the measured grasp
        state, never the commanded target, or a physically-failed grasp can report success.
        The node subscribes to the robotiq ``~/position_percent`` topic for this. M6 MUST
        confirm this percent maps onto the offline buffer's ``grip_pos`` scale/convention.
        """
        with self._lock:
            self._measured_grip = float(pct) / 100.0
            if self._obs_snapshot is not None and self._robot_joints is not None:
                snap = dict(self._obs_snapshot)
                snap["state"] = self._state_vec()
                self._obs_snapshot = snap

    def post_event(self, name: str, value: bool = True) -> None:
        with self._lock:
            if name in self._events:
                self._events[name] = bool(value)

    def _state_vec(self) -> np.ndarray:
        # observation.state = [q1..q6, grip_pos]. grip_pos MUST be the MEASURED gripper
        # position (W4/§5 AND-gate). Falls back to the commanded fraction only until the
        # first measurement arrives (robot bring-up), so a missing sensor is visible rather
        # than silently reporting the commanded value as if measured.
        if self._measured_grip is not None:
            gp = float(self._measured_grip)
        else:
            gp = float(self._gripper_pct) / 100.0
        return np.concatenate([self._robot_joints.astype(np.float32),
                               np.array([gp], np.float32)]).astype(np.float32)

    # ================================================================== #
    # intervening ground truth (bridge ~/eef/state == ENGAGED, §5)
    # ================================================================== #
    def _is_engaged(self) -> bool:
        return str(self._eef_state.get("state", "")) == "ENGAGED"

    # ================================================================== #
    # ZMQ REP server (dedicated thread; NEVER touches rclpy)
    # ================================================================== #
    def _serve_zmq(self) -> None:
        poller = zmq.Poller()
        poller.register(self._rep, zmq.POLLIN)
        while not self._stop.is_set():
            socks = dict(poller.poll(timeout=100))
            if self._rep not in socks:
                continue
            try:
                raw = self._rep.recv()
            except zmq.Again:
                continue
            t0 = time.perf_counter_ns()
            try:
                msg = unpack(raw)
                cmd = msg.get("cmd")
                if cmd == "reset":
                    rep = self._handle_reset()
                elif cmd == "step":
                    rep = self._handle_step(msg)
                else:
                    rep = {"error": "unknown cmd %r" % cmd}
            except Exception as exc:  # never let the REP thread die mid-request
                self._last_error = repr(exc)
                # fail-closed: a well-formed REP with step_valid=false so the actor drops
                # the tick rather than hanging on a dead peer (CONTRACTS §3).
                rep = self._rep_dict(None, False, False, None, self.state,
                                     self._eef_state, self._empty_events())
                rep["error"] = repr(exc)
            self._rep.send(pack(rep))
            if self._log_latency:
                self.rep_latencies_ns.append(time.perf_counter_ns() - t0)

    def _park_for_new_frame(self):
        """Block (bounded frame_wait_ms) until a snapshot with a NEW cam1 frame_id and a
        joint state is available. Returns the snapshot (possibly stale on timeout)."""
        deadline = self._clock() + self.frame_wait_ms / 1000.0
        while True:
            with self._lock:
                snap = self._obs_snapshot
                fid = -1 if snap is None else int(snap.get("frame_id", -1))
                have_joints = snap is not None and "state" in snap
            if snap is not None and have_joints and fid > self._last_served_frame_id:
                return snap
            if self._clock() >= deadline:
                return snap  # serve stale -> freshness guard flags step_valid=false
            time.sleep(0.001)

    def _handle_step(self, msg: dict) -> dict:
        action = np.asarray(msg.get("action"), dtype=np.float32).reshape(-1)
        snap = self._park_for_new_frame()
        with self._lock:
            state = self.state
            engaged = self._is_engaged()

            if snap is None or "state" not in snap:
                # events are LATCHED (S3): an invalid tick delivers nothing, keeps them.
                return self._rep_dict(None, False, False, None, state, self._eef_state,
                                      self._empty_events())

            fid = int(snap.get("frame_id", -1))
            fresh_ok = self._freshness_ok(snap)
            glide_ok = not self._glide_active(snap)
            q_now = np.asarray(snap["state"][:6], float)
            grip_now = float(snap["state"][6])

            # executed_action = FK delta between consecutive SERVED obs (§1.1), computed in
            # POLICY and HUMAN alike. The gripper class is the ACHIEVED class from the
            # measured grip-position delta (W1): in HUMAN this reflects the human's grasp,
            # not a stale POLICY class; in POLICY it likewise reflects what happened.
            executed = None
            if self._q_obs_prev is not None:
                gcls_exec = self._executed_gripper_class(self._grip_obs_prev, grip_now)
                executed = executed_delta(
                    self._q_obs_prev, q_now, self.step_size, self.rot_step_size,
                    gripper_class=gcls_exec)

            intervening = engaged and state == HUMAN
            base_valid = state in _VALID_STATES and fresh_ok and glide_ok
            # executed_action MUST be present when step_valid (§1.1); first-ever obs (and
            # the first tick after a HANDOVER/HANDBACK/reset boundary that cleared
            # _q_obs_prev, C2) has no predecessor -> not valid.
            step_valid = bool(base_valid and executed is not None)

            # advance the policy drive target ONLY on a valid POLICY step with a fresh
            # frame (exactly one action per served frame, §4).
            if state == POLICY and fid > self._last_served_frame_id and fresh_ok and glide_ok:
                self._apply_policy_action(action)

            self._last_served_frame_id = fid
            self._q_obs_prev = q_now
            self._grip_obs_prev = grip_now

            if not fresh_ok:
                self._fresh_fail_streak += 1
                if self._fresh_fail_streak >= self.freshness_fault_n:
                    self.state = FAULT
            else:
                self._fresh_fail_streak = 0

            # events are delivered + drained ONLY on a valid tick the actor will keep (S3);
            # otherwise they stay latched so an operator SUCCESS/FP_VETO is never lost.
            if step_valid:
                out_events = self._events
                self._events = self._empty_events()
            else:
                out_events = self._empty_events()

            return self._rep_dict(snap, step_valid, intervening,
                                  executed if step_valid else None,
                                  self.state, self._eef_state, out_events)

    def _handle_reset(self) -> dict:
        # Trigger the reset protocol on the arbiter thread and wait (bounded) for it.
        self._reset_done.clear()
        self._pending_reset.set()
        self._reset_done.wait(timeout=25.0)
        with self._lock:
            snap = self._obs_snapshot
            self._last_served_frame_id = -1
            self._q_obs_prev = None
            if snap is not None and "state" in snap:
                self._q_obs_prev = np.asarray(snap["state"][:6], float)
                self._last_served_frame_id = int(snap.get("frame_id", -1))
            return self._rep_dict(snap, snap is not None and "state" in snap, False, None,
                                  self.state, self._eef_state, self._empty_events())

    def _freshness_ok(self, snap: dict) -> bool:
        """Per-sensor freshness guard (§4): stamps must agree within skew and be recent."""
        if snap is None:
            return False
        ts = [snap.get("t_cam1"), snap.get("t_cam2"), snap.get("t_joints")]
        if any(t is None for t in ts):
            return False
        skew = (max(ts) - min(ts)) * 1000.0
        if skew > self.freshness_skew_ms:
            return False
        age = (self._clock() - max(ts)) * 1000.0
        # age can be negative if the node uses a different clock domain; only reject on a
        # clearly stale positive age.
        if age > self.freshness_age_ms:
            return False
        return True

    def _executed_gripper_class(self, grip_prev, grip_now) -> float:
        """ACHIEVED gripper class from the measured grip-position delta over an obs pair
        (§1.1, W1). Works in HUMAN and POLICY alike, so an intervention no longer stores a
        stale POLICY gripper class. ``grip_open_is_low`` encodes the dataset convention
        (small grip_pos == open); M6 confirms it against the real robotiq scale."""
        if grip_prev is None:
            return float(self._gripper_class)
        dg = float(grip_now) - float(grip_prev)
        if abs(dg) < self.grip_move_thresh:
            return float(_GRIP_STAY)
        opening = (dg < 0.0) if self.grip_open_is_low else (dg > 0.0)
        return float(_GRIP_OPEN if opening else _GRIP_CLOSE)

    def _glide_active(self, snap) -> bool:
        """True while the reset glide (§6/S4) is in progress -> force step_valid=false so
        no glide motion is stored. Exits when the arm reaches ``fixed_reset_joint_positions``
        within tol OR the bounded settle window expires."""
        if self._glide_goal is None:
            return False
        reached = False
        if self._robot_joints is not None:
            reached = (float(np.max(np.abs(self._robot_joints - self._glide_goal)))
                       <= self.reset_settle_tol_rad)
        if reached or self._clock() >= self._glide_deadline:
            self._glide_goal = None
            return False
        return True

    def _rep_dict(self, snap, step_valid, intervening, executed, state, eef, events) -> dict:
        if snap is None:
            obs = {"state": np.zeros(7, np.float32), "cam1_jpeg": b"", "cam2_jpeg": b"",
                   "frame_id": -1, "t_cam1": 0.0, "t_cam2": 0.0, "t_joints": 0.0}
        else:
            obs = {
                "state": np.asarray(snap.get("state", np.zeros(7)), np.float32),
                "cam1_jpeg": snap.get("cam1_jpeg", b""),
                "cam2_jpeg": snap.get("cam2_jpeg", b""),
                "frame_id": int(snap.get("frame_id", -1)),
                "t_cam1": float(snap.get("t_cam1", 0.0)),
                "t_cam2": float(snap.get("t_cam2", 0.0)),
                "t_joints": float(snap.get("t_joints", 0.0)),
            }
        return {
            "obs": obs,
            "step_valid": bool(step_valid),
            "intervening": bool(intervening),
            "executed_action": (None if executed is None else np.asarray(executed, np.float32)),
            "gateway_state": state,
            "eef_state": dict(eef or {}),
            "events": dict(events),
            "seq": int(obs["frame_id"]),
        }

    @staticmethod
    def _empty_events() -> dict:
        return {"success": False, "failure": False, "rerecord": False,
                "take_over": False, "return": False, "fp_veto": False}

    # ================================================================== #
    # policy-leader synthesis (§3.3) — runs under _lock in the REP thread
    # ================================================================== #
    def _ensure_drive_seed(self) -> bool:
        """Seed the drive integrator + branch lock from live robot joints if unseeded."""
        if self._q_cmd is not None:
            return True
        if self._robot_joints is None:
            return False
        self._seed_drive(self._robot_joints)
        return True

    def _seed_drive(self, q_live) -> None:
        q = np.asarray(q_live, float).reshape(6).copy()
        self._q_cmd = q
        T = fk(q)
        self._p_cmd = T[:3, 3].copy()
        self._R_cmd = T[:3, :3].copy()
        self.ik.reseed(q)

    def _apply_policy_action(self, action: np.ndarray) -> None:
        if not self._ensure_drive_seed():
            return
        a = np.asarray(action, float).reshape(-1)
        # gripper class first (a zero-motion command may still toggle the gripper).
        gcls = int(round(float(a[6]))) if a.shape[0] >= 7 else _GRIP_STAY
        # exact-zero motion -> HOLD pose (no IK), matching EefDeltaController's zero-delta
        # fast path; keeps the REP hot path free of analytic IK when the actor commands no
        # translation/rotation (also the threading-gate measurement path, §4.1b).
        if float(np.max(np.abs(a[:6]))) < 1e-9:
            self._set_gripper_class(gcls)
            return
        # position governor: clamp per-tick TCP delta to v_max_policy/control_hz (§7).
        dpos = a[:3] * self.step_size
        vcap = self.v_max_policy / self.control_hz
        n = float(np.linalg.norm(dpos))
        if n > vcap and n > 1e-12:
            dpos = dpos * (vcap / n)
        # rotation: axis-angle delta, capped to w_max_policy/control_hz-equivalent range.
        drot = a[3:6] * self.rot_step_size
        wcap = self.w_max_policy
        nr = float(np.linalg.norm(drot))
        if nr > wcap and nr > 1e-12:
            drot = drot * (wcap / nr)

        p_target = self._p_cmd + dpos
        # EE workspace box clamp (§3.3).
        if self._ee_low is not None:
            p_target = np.clip(p_target, self._ee_low, self._ee_high)
        # BODY-frame rotation delta (post-multiply), matching executed_delta /
        # axis_angle_delta = R_cmd^T @ R_next (kinematics §1.1) and the offline converter
        # (W2). A base-frame pre-multiply would map the policy's learned wx,wy,wz onto the
        # wrong physical axis and break commanded<->executed rotation consistency.
        R_target = self._R_cmd @ _aa_to_R(drot)
        T_target = np.eye(4)
        T_target[:3, :3] = R_target
        T_target[:3, 3] = p_target

        q_sol = self.ik.solve(T_target)
        if q_sol is None:
            return  # HOLD: keep held target (do not advance _p_cmd/_R_cmd)

        # max-deviation-from-live clamp (§3.3): reject a target too far from actual pose.
        if self._robot_joints is not None:
            if float(np.max(np.abs(q_sol - self._robot_joints))) > self.max_deviation_rad:
                return
        # per-joint dataset envelope x1.2 clip (§3.3).
        if self._env_lo is not None:
            q_sol = np.clip(q_sol, self._env_lo, self._env_hi)

        # commit — recompute p/R from the (possibly envelope-clipped) committed joints and
        # re-anchor the IK seed to them (S2) so the branch-lock seed never drifts from the
        # actually-published command near the joint-envelope boundary.
        self._q_cmd = q_sol
        self.ik.q_prev = q_sol.copy()
        Tc = fk(q_sol)
        self._p_cmd = Tc[:3, 3].copy()
        self._R_cmd = Tc[:3, :3].copy()
        self._set_gripper_class(gcls)

    def _set_gripper_class(self, gcls: int) -> None:
        self._gripper_class = gcls
        self._gripper_active = True  # a real command exists -> the gripper MUX may publish
        if gcls == _GRIP_CLOSE:
            self._gripper_pct = 0.0
        elif gcls == _GRIP_OPEN:
            self._gripper_pct = 100.0
        # _GRIP_STAY -> hold current pct

    # ================================================================== #
    # timer tick (called by the rclpy node's 30 Hz publish timer)
    # ================================================================== #
    def publish_tick(self):
        """Return (joint_target(6,) or None, gripper_pct or None) for the node to publish
        on the REAL topics — the JOINT MUX and GRIPPER MUX (§3.3, §3.8). Exactly one
        logical source is selected by the arbiter state; the caller publishes verbatim."""
        with self._lock:
            if self.state in (PAUSED, FAULT, HANDOVER, HANDBACK):
                # Bridge is paused / robot holds; publish nothing new (mux emits no source
                # so no dual-writer, and the bridge watchdog halts if this persists).
                return None, None
            if self.state == HUMAN and self.mux_source == SRC_HUMAN:
                # HUMAN passthrough — ONLY while engaged, so it always feeds the clutch.
                if self._is_engaged() and self._human_joints is not None:
                    jt = self._human_joints.copy()
                    gp = self._human_gripper
                    return jt, gp
                return None, None
            if self.state == POLICY and self.mux_source == SRC_POLICY:
                jt = None if self._q_cmd is None else self._q_cmd.copy()
                # W3: do NOT actuate the gripper from bring-up (0.0 == CLOSE) before a real
                # command / episode reset — only publish once the gripper MUX is active.
                gp = self._gripper_pct if self._gripper_active else None
                return jt, gp
            return None, None

    # ================================================================== #
    # arbiter (own thread; owns all bridge-service calls)
    # ================================================================== #
    def request_take_over(self) -> None:
        with self._lock:
            if self.state == POLICY:
                self._pending_take_over = True

    def request_return(self) -> None:
        with self._lock:
            if self.state == HUMAN:
                self._pending_return = True

    def request_estop(self) -> None:
        """Software E-STOP (UI convenience; the physical UR e-stop stays primary). Sets the
        arbiter to PAUSED IMMEDIATELY so the mux stops publishing any new command this tick,
        and flags the arbiter thread to pause the bridge (~/pause -> robot holds)."""
        with self._lock:
            self.state = PAUSED
            self.mux_source = SRC_POLICY
            self._pending_take_over = False
            self._pending_return = False
            self._pending_estop = True

    def status_payload(self) -> dict:
        """The ``~/state`` broadcast payload (B). Keeps the original
        {gateway_state, mux_source, engaged} fields (M5's relay reads them) and adds the
        bridge engage/reject telemetry so the UI shows live engage-gate feedback without
        subscribing to the bridge topic itself."""
        with self._lock:
            eef = dict(self._eef_state or {})
            return {
                "gateway_state": self.state,
                "mux_source": self.mux_source,
                "engaged": self._is_engaged(),
                "eef_state": eef,
                "reject_reason": eef.get("reject_reason"),
                "sigma_min": eef.get("sigma_min"),
                "joint_gap": eef.get("joint_gap"),
                "last_error": self._last_error,
            }

    def _arbiter_loop(self) -> None:
        period = 1.0 / max(self.engage_retry_hz, 1.0)
        engaging = False
        while not self._stop.is_set():
            if self._pending_reset.is_set():
                self._do_reset()
                self._pending_reset.clear()
                self._reset_done.set()

            with self._lock:
                do_estop = self._pending_estop
                self._pending_estop = False
            if do_estop:
                # state is already PAUSED (set immediately in request_estop); now hold the
                # arm at the bridge. Disengage first if we were mid-intervention.
                if self._is_engaged():
                    self.bridge_call("eef_disengage")
                self.bridge_call("pause")
                with self._lock:
                    self.state = PAUSED

            with self._lock:
                state = self.state
                pend_to = self._pending_take_over
                pend_ret = self._pending_return

            if state == POLICY and pend_to:
                # TAKE OVER (§3.4): pause -> mux HUMAN -> engage (retry until ENGAGED).
                self.bridge_call("pause")
                with self._lock:
                    self.state = HANDOVER
                    self.mux_source = SRC_HUMAN
                    self._pending_take_over = False
                    # C2: break the executed_action obs-pair across the boundary so the
                    # first ENGAGED tick cannot store a POLICY->HUMAN settling delta.
                    self._q_obs_prev = None
                engaging = True

            if engaging:
                with self._lock:
                    st = self.state
                if st == HANDOVER:
                    self.bridge_call("eef_engage")
                    if self._is_engaged():
                        with self._lock:
                            self.state = HUMAN
                        engaging = False
                else:
                    engaging = False

            if state == HUMAN and pend_ret:
                # RETURN (§3.5): disengage -> mux POLICY -> reseed from live -> resume.
                self.bridge_call("eef_disengage")
                with self._lock:
                    self.state = HANDBACK
                    self.mux_source = SRC_POLICY
                    self._pending_return = False
                    if self._robot_joints is not None:
                        self._seed_drive(self._robot_joints)  # stale-state discipline
                    # C2: clear the obs-pair predecessor so the first post-handback POLICY
                    # step does NOT store the human/settling motion in the gap as a valid
                    # POLICY executed_action (matches _handle_reset).
                    self._q_obs_prev = None
                ok = self.bridge_call("resume")
                with self._lock:
                    self.state = POLICY if ok else PAUSED
                    # force a fresh obs round-trip: next actor step must see a new frame
                    self._last_served_frame_id = -1

            time.sleep(period)

    def _do_reset(self) -> None:
        """Episode reset (§6): pause -> glide to fixed_reset -> open gripper -> resume."""
        self.bridge_call("pause")
        with self._lock:
            self.state = HANDBACK  # glide ticks are step_valid=false
            self.mux_source = SRC_POLICY
            if self._reset_q is not None:
                self._glide_to(self._reset_q)
                # S4: hold the glide window open (step_valid=false) until the arm actually
                # reaches fixed_reset within tol or the settle timeout — resume() can return
                # before the bridge slew finishes, so POLICY alone is not enough (§6).
                self._glide_goal = self._reset_q.copy()
                self._glide_deadline = self._clock() + self.reset_settle_timeout_s
            elif self._robot_joints is not None:
                self._seed_drive(self._robot_joints)
            self._set_gripper_class(_GRIP_OPEN)
        ok = self.bridge_call("resume")
        with self._lock:
            self.state = POLICY if ok else PAUSED

    def _glide_to(self, q_goal) -> None:
        # Seed the drive to the goal; the bridge slew clamp bounds the actual speed. For
        # M4 (no robot) we snap the commanded target; the real glide is bounded downstream.
        self._seed_drive(np.asarray(q_goal, float).reshape(6))

    # ================================================================== #
    # latency diagnostics (threading gate §4.1b)
    # ================================================================== #
    def rep_latency_percentile(self, p: float) -> float:
        if not self.rep_latencies_ns:
            return 0.0
        arr = np.asarray(self.rep_latencies_ns, float) / 1e6  # ms
        return float(np.percentile(arr, p))


def _aa_to_R(rv):
    rv = np.asarray(rv, float).reshape(3)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        return np.eye(3)
    ax = rv / ang
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
