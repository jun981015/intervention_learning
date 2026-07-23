"""realhil.kinematics — FK + branch-locked IK for the policy drive path (DESIGN §3.3).

Two responsibilities, both frozen against validated code:

1. **FK** — port of ``artifacts/hilserl/joint_to_ee.py`` (placo-free, sub-mm at rest;
   the EXACT recipe the offline buffer + executed-action rule use, CONTRACTS.md
   "Executed-action storage rule"). Used both to build 7D offline actions (M1) and to
   compute the FK-achieved delta every gateway tick (executed_action, §4.5).

2. **Branch-locked IK** — wraps the gello submodule ``ur_kin`` helpers (M4).

NUMPY-ONLY (no scipy). ``artifacts/hilserl/joint_to_ee.py`` uses
``scipy.spatial.transform.Rotation``; this module reproduces the SAME chain with a
pure-numpy rotation stack instead, because the ROS gateway (which imports this module
via PYTHONPATH on the robot PC) depends only on rclpy/numpy/pyzmq — scipy is NOT a
gateway dependency (DESIGN §4.1a). The pure-numpy path is byte-identical in method to
``artifacts/hilserl/build_offline_buffer.py`` (the scipy-free FK that actually built the
rescued buffer), and ``tests/test_kinematics.py`` asserts it reproduces the original 4D
position actions of the rescued dataset to sub-micrometre tolerance.

7D action space — the rotation delta (wx, wy, wz, axis-angle) is a first-class part of
the executed action (not held at anchor — that was the 4D v0 fallback). FK therefore
returns the full pose so consecutive-obs rotation deltas can be extracted as axis-angle
per CONTRACTS §1.1: ``axis_angle( FK_rot(q_k)^-1 · FK_rot(q_{k+1}) )``.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

# --------------------------------------------------------------------------- #
# UR7e forward kinematics — URDF joint origins (default_kinematics.yaml).
# Each joint i is a fixed RPY(extrinsic-xyz)+XYZ transform followed by a rotation
# about the joint's local Z axis. base_link frame; no tool offset (recorded TCP ==
# flange, validated to 0.85 mm at rest by artifacts/hilserl/joint_to_ee.py).
# --------------------------------------------------------------------------- #
DEFAULT_KIN_YAML = "/opt/ros/jazzy/share/ur_description/config/ur7e/default_kinematics.yaml"
_LINK_ORDER = ["shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3"]
UR_JOINT_NAMES = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]


def _Rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _Rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rpyxyz_to_T(p: dict) -> np.ndarray:
    # URDF RPY == extrinsic xyz == intrinsic ZYX == Rz(yaw) @ Ry(pitch) @ Rx(roll).
    # Identical to scipy ``R.from_euler("xyz", [roll,pitch,yaw]).as_matrix()``.
    T = np.eye(4)
    T[:3, :3] = _Rz(p["yaw"]) @ _Ry(p["pitch"]) @ _Rx(p["roll"])
    T[:3, 3] = [p["x"], p["y"], p["z"]]
    return T


def _Rz4(a: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _Rz(a)
    return T


def _load_fixed_transforms(kin_yaml: str = DEFAULT_KIN_YAML) -> list[np.ndarray]:
    import yaml
    with open(kin_yaml) as f:
        kin = yaml.safe_load(f)["kinematics"]
    return [_rpyxyz_to_T(kin[k]) for k in _LINK_ORDER]


# Loaded once at import (matches artifacts/hilserl/joint_to_ee.py). If the URDF
# kinematics yaml is unavailable (e.g. a non-ROS test box), the caller can pass an
# explicit ``fixed`` list to fk()/fk_batch().
try:
    _FIXED: list[np.ndarray] | None = _load_fixed_transforms()
except (FileNotFoundError, OSError):  # pragma: no cover - env-dependent
    _FIXED = None


def _fixed_or_default(fixed: list[np.ndarray] | None) -> list[np.ndarray]:
    f = fixed if fixed is not None else _FIXED
    if f is None:
        raise RuntimeError(
            f"UR kinematics yaml not found ({DEFAULT_KIN_YAML}); pass fixed=... to fk()."
        )
    return f


def fk(q_rad, tool: "np.ndarray | None" = None, fixed: list[np.ndarray] | None = None) -> np.ndarray:
    """Forward kinematics: 6 UR joint angles -> 4x4 base->TCP homogeneous transform.

    Numpy port of ``artifacts/hilserl/joint_to_ee.py:fk`` (byte-parity discipline —
    do not re-derive). ``q_rad`` is [shoulder_pan..wrist_3] in radians (URDF order ==
    ``observation.state[:6]``). ``tool`` is an optional 4x4 flange->TCP offset (None on
    this dataset). Returns a 4x4 transform in the UR RTDE base frame.
    """
    q = np.asarray(q_rad, dtype=float)
    T = np.eye(4)
    F = _fixed_or_default(fixed)
    for i in range(6):
        T = T @ F[i] @ _Rz4(q[i])
    if tool is not None:
        T = T @ tool
    return T


def fk_batch(q_rad_seq, fixed: list[np.ndarray] | None = None) -> np.ndarray:
    """FK over an (N,6) array of joint configs -> (N,4,4)."""
    q_seq = np.asarray(q_rad_seq, dtype=float)
    return np.stack([fk(q, fixed=fixed) for q in q_seq], axis=0)


def rotmat_to_axis_angle(Rm: np.ndarray) -> np.ndarray:  # noqa: N803
    """3x3 rotation matrix -> axis-angle rotation vector (axis * angle), radians.

    Equivalent to ``scipy Rotation.from_matrix(Rm).as_rotvec()``. Numerically robust at
    the two singular cases (angle -> 0 and angle -> pi).
    """
    Rm = np.asarray(Rm, dtype=float)
    tr = np.clip((np.trace(Rm) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(tr)
    if angle < 1e-8:
        return np.zeros(3)
    if abs(angle - np.pi) < 1e-6:
        # Near pi: (R + I)/2 = axis outer axis; recover |axis components| then fix signs.
        A = (Rm + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, 1.0))
        # Fix relative signs off the largest component.
        k = int(np.argmax(axis))
        for j in range(3):
            if j != k:
                axis[j] = np.copysign(axis[j], A[k, j])
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        return axis * angle
    rx = Rm[2, 1] - Rm[1, 2]
    ry = Rm[0, 2] - Rm[2, 0]
    rz = Rm[1, 0] - Rm[0, 1]
    v = np.array([rx, ry, rz]) / (2.0 * np.sin(angle))
    return v * angle


def axis_angle_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
    """Axis-angle rotation vector -> 3x3 rotation matrix (Rodrigues). Inverse of above."""
    rotvec = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.eye(3)
    axis = rotvec / angle
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def axis_angle_delta(q_a, q_b, fixed: list[np.ndarray] | None = None) -> np.ndarray:
    """Per-tick 7D-consistent rotation delta between two joint configs (CONTRACTS §1.1).

    Returns the axis-angle vector of ``FK_rot(q_a)^-1 · FK_rot(q_b)`` — the relative
    rotation from pose a to pose b expressed in a's (EE/body) frame, exactly the
    quantity the gateway stores as ``executed_action[3:6]`` every tick and the offline
    buffer converter stores per consecutive-obs pair. Radians; NOT yet normalized by
    ``rot_step_size`` (the caller divides).
    """
    Ra = fk(q_a, fixed=fixed)[:3, :3]
    Rb = fk(q_b, fixed=fixed)[:3, :3]
    return rotmat_to_axis_angle(Ra.T @ Rb)


def executed_delta(
    q_prev,
    q_next,
    step_size: float = 0.05,
    rot_step_size: float = 0.12,
    gripper_class: float = 1.0,
    fixed: list[np.ndarray] | None = None,
) -> np.ndarray:
    """FK-achieved 7D executed action between two served observations (§1.1).

    Returns ``[dx,dy,dz, wx,wy,wz, g]`` float32(7,):
      * ``dx,dy,dz``  = (FK_pos(q_next) - FK_pos(q_prev)) / step_size          (base frame)
      * ``wx,wy,wz``  = axis_angle(FK_rot(q_prev)^-1 · FK_rot(q_next)) / rot_step_size
      * ``g``         = ``gripper_class`` (caller supplies; discrete {0,1,2})

    Used for POLICY and INTERVENTION steps alike (the v2 executed-action-storage rule).
    ``rot_step_size`` default 0.12 rad is the M1-chosen normalization constant frozen in
    CONTRACTS.md §1 (see convert_offline_buffer.py for the rationale).
    """
    Ta = fk(q_prev, fixed=fixed)
    Tb = fk(q_next, fixed=fixed)
    dpos = (Tb[:3, 3] - Ta[:3, 3]) / step_size
    drot = rotmat_to_axis_angle(Ta[:3, :3].T @ Tb[:3, :3]) / rot_step_size
    return np.array([dpos[0], dpos[1], dpos[2], drot[0], drot[1], drot[2], gripper_class], dtype=np.float32)


# --------------------------------------------------------------------------- #
# ur_kin import (gello submodule, pure-numpy, ROS-free).
#
# On the robot PC the gello package is on PYTHONPATH via the colcon overlay, so
# ``from ur_gello_bringup import ur_kin`` works directly. On a dev/test box (no
# overlay) we add the submodule source to sys.path. NEVER copy ur_kin — that would
# duplicate ~700 LOC of validated closed-form IK and silently drift from the
# submodule the bridge itself uses. BranchLockedIK factors ONLY the ~45-line
# selection policy of ``EefDeltaController._ik_branchlock`` (eef_delta.py:250-295)
# on top of the imported helpers.
# --------------------------------------------------------------------------- #
_TWO_PI = 2.0 * math.pi
_UR_KIN_REL = os.path.join("gello_software", "ros2_ur_ws", "src", "ur_gello_bringup")


def _ur_kin_candidate_paths() -> "list[str]":
    cands = []
    env = os.environ.get("UR_GELLO_BRINGUP_SRC")
    if env:
        cands.append(env)
    # real_hil_rl/src/realhil/kinematics.py -> intervention_learning/ (repo root)
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    cands.append(os.path.join(repo_root, _UR_KIN_REL))                       # submodule under repo
    cands.append(os.path.join(os.path.dirname(repo_root), _UR_KIN_REL))      # sibling checkout
    cands.append(os.path.join("/home/theo_lab/gello_software", "ros2_ur_ws", "src", "ur_gello_bringup"))
    return cands


def import_ur_kin():
    """Import and return the gello ``ur_kin`` module (with a sys.path fallback)."""
    try:
        from ur_gello_bringup import ur_kin  # type: ignore
        return ur_kin
    except Exception:
        pass
    for cand in _ur_kin_candidate_paths():
        if cand and os.path.isdir(os.path.join(cand, "ur_gello_bringup")):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            try:
                from ur_gello_bringup import ur_kin  # type: ignore
                return ur_kin
            except Exception:
                continue
    raise ImportError(
        "ur_gello_bringup.ur_kin not importable. On the robot PC source the colcon "
        "overlay; on a dev box set UR_GELLO_BRINGUP_SRC to the ur_gello_bringup dir."
    )


class BranchLockedIK:
    """Persisted-branch analytic IK for the policy drive path (DESIGN §3.3).

    Wraps the gello ``ur_kin`` closed-form solver and factors the branch-lock
    *selection policy* of ``EefDeltaController._ik_branchlock`` (eef_delta.py:250-295)
    WITHOUT touching the submodule:

      1. enumerate all analytic branches (``_ik_analytic_tagged`` -> ``ik_analytic``);
      2. **branch0 filter** — keep only solutions on the persisted branch (``self.branch0``),
         re-seeded from live joints at every POLICY-source (re)seed; suspended at an
         elbow(q3~0)/wrist_2(q5~0) merge where the branch labels collapse;
      3. **re-anchor** each surviving solution to the live seed with ``wrapped_nearest``
         (undo the analytic (-pi,pi] wrap so continuity is measured in true joint space);
      4. **joint-limit filter** (hard, margin 0), then acceptance vs ``limit_margin``;
      5. **weighted-norm argmin** — nearest solution to the seed under ``W_BRANCH``.

    The persisted ``branch0`` + branch0 filter is what guarantees ZERO branch flips
    across ticks: a target that can only be reached by leaving the branch (or that
    pushes the on-branch solution out of joint limits) returns ``None`` (a HOLD signal
    for the caller) rather than silently reconfiguring the whole arm. This is a pure,
    ROS-free, unit-testable object (``tests/test_ik_branchlock.py``); the raw
    multi-solution IK is NEVER streamed (DESIGN §3.3).

    ``ur_kin.fk`` (DH) is numerically identical to :func:`fk` (URDF) on this robot
    (verified sub-nm in position AND rotation), so drive targets built with either FK
    and executed_action stored via :func:`executed_delta` are mutually consistent.

    Poses are in the base->flange (tool0) frame. ``tool`` is an optional 4x4 flange->TCP
    offset (None on the v0 banana dataset: recorded TCP == flange).
    """

    def __init__(
        self,
        tool: "np.ndarray | None" = None,
        branch_weights: "np.ndarray | None" = None,
        limit_margin_rad: float = 0.05,
        max_joint_step_rad: float = 0.12,
        ur_kin_mod=None,
    ) -> None:
        uk = ur_kin_mod if ur_kin_mod is not None else import_ur_kin()
        self._uk = uk
        self._fk = uk.fk
        self._ik_analytic = uk.ik_analytic
        self._branch_id = uk.branch_id
        self._wrapped_nearest = uk.wrapped_nearest
        self._within = uk.within_joint_limits
        self._tagged = getattr(uk, "_ik_analytic_tagged", None)

        if branch_weights is None:
            self.branch_w = np.diag(np.asarray(uk.W_BRANCH, dtype=float)).astype(float).reshape(6)
        else:
            self.branch_w = np.asarray(branch_weights, dtype=float).reshape(6)
        self.limit_margin = float(limit_margin_rad)
        # Per-tick per-joint step cap. A branch flip / singularity crossing is O(pi) in
        # some joint, so any solution whose max |dq| exceeds this is a HOLD, not a flip
        # (mirrors EefDeltaController's REJECT_BRANCH_JUMP / REJECT_STEP_FLOOR). Physical
        # ceiling is VELOCITY_LIMITS(=pi)/30 ~= 0.105 rad/tick; default sits just above.
        self.max_joint_step = float(max_joint_step_rad)

        self.tool = None if tool is None else np.asarray(tool, dtype=float)
        self.tool_inv = None
        if self.tool is not None:
            R = self.tool[:3, :3]
            p = self.tool[:3, 3]
            Ti = np.eye(4)
            Ti[:3, :3] = R.T
            Ti[:3, 3] = -R.T @ p
            self.tool_inv = Ti

        # Persisted branch-lock state (None until reseed()).
        self.branch0 = -1
        self.q_prev: "np.ndarray | None" = None
        self.last_branch = -1
        self.last_step_wnorm = 0.0

    # -- FK convenience (base->TCP) --------------------------------------- #
    def fk_tcp(self, q) -> np.ndarray:
        """base->TCP pose for joints ``q`` (== base->flange when ``tool`` is None)."""
        T = self._fk(np.asarray(q, dtype=float).reshape(6))
        return T if self.tool is None else T @ self.tool

    # -- (re)seed --------------------------------------------------------- #
    def reseed(self, q_live) -> int:
        """Re-anchor the branch lock at the live joints (POLICY-source (re)seed, §3.5).

        Sets ``branch0 = branch_id(q_live)`` and the running seed to ``q_live``. Called
        at boot and after every hand-back so the first post-handback IK locks onto the
        robot's actual configuration. Returns the selected ``branch0``.
        """
        q = np.asarray(q_live, dtype=float).reshape(6).copy()
        self.q_prev = q
        self.branch0 = int(self._branch_id(q))
        return self.branch0

    # -- internals -------------------------------------------------------- #
    def _wnorm(self, dq: np.ndarray) -> float:
        return float(math.sqrt(np.sum(self.branch_w * (dq * dq))))

    def _tagged_solutions(self, T_flange):
        if self._tagged is not None:
            return list(self._tagged(T_flange))
        return [(int(self._branch_id(q)), q) for q in self._ik_analytic(T_flange)]

    # -- solve ------------------------------------------------------------ #
    def solve(
        self,
        target_pose: np.ndarray,
        q_seed: "np.ndarray | None" = None,
        max_joint_step_rad: "float | None" = None,
    ) -> "np.ndarray | None":
        """Branch-locked joint solution for ``target_pose`` (base->TCP), or ``None``.

        ``q_seed`` overrides the running seed for this call (defaults to the last
        returned solution / the reseed value). On success the running seed advances to
        the returned joints. ``None`` means HOLD: no on-branch, in-limit solution within
        the per-tick step cap exists — the caller must re-publish the held target (never
        flip branches). ``max_joint_step_rad`` overrides the constructor cap; pass
        ``float('inf')`` to disable it (raw nearest-on-branch behaviour).
        """
        cap = self.max_joint_step if max_joint_step_rad is None else float(max_joint_step_rad)
        seed = self.q_prev if q_seed is None else np.asarray(q_seed, dtype=float).reshape(6)
        if seed is None:
            raise RuntimeError("BranchLockedIK.solve() before reseed()/q_seed — no branch anchor")

        T = np.asarray(target_pose, dtype=float)
        T_flange = T if self.tool_inv is None else T @ self.tool_inv

        tagged = self._tagged_solutions(T_flange)
        if not tagged:
            return None

        # Merge point: elbow (q3, idx2) ~ 0 or wrist_2 (q5, idx4) ~ 0 -> branch labels
        # collapse; suspend the branch filter and rely on nearest-solution + limits.
        merge = (
            abs(math.remainder(float(seed[2]), _TWO_PI)) < 0.05
            or abs(math.remainder(float(seed[4]), _TWO_PI)) < 0.05
        )

        pool = tagged
        if not merge and self.branch0 >= 0:
            on_branch = [(bid, q) for (bid, q) in tagged if bid == self.branch0]
            if on_branch:
                pool = on_branch

        # Re-anchor each candidate to the seed (undo (-pi,pi] wrap; elbow untouched),
        # carrying the branch id so the chosen solution's branch is known without a
        # second full IK (``self.last_branch``).
        reanch = [(bid, self._wrapped_nearest(q, seed)) for (bid, q) in pool]

        # Hard joint-limit filter (margin 0). Keep the acceptance-margin test for after
        # argmin so a marginal violation is reported as a reject, not silently dropped.
        limited = [(bid, q) for (bid, q) in reanch if self._within(q, margin=0.0)]
        if limited:
            reanch = limited

        best_bid, best = min(reanch, key=lambda t: self._wnorm(t[1] - seed))

        # Acceptance stack:
        #  (1) joint-limit margin;
        #  (2) per-tick step cap — a solution that jumps O(pi) in some joint is a
        #      singularity crossing / branch escape that the branch0 filter turned into a
        #      mirror config; HOLD rather than publish that whole-arm reconfiguration.
        if not self._within(best, margin=self.limit_margin):
            return None
        max_dq = float(np.max(np.abs(best - seed)))
        if max_dq > cap:
            return None

        self.last_step_wnorm = self._wnorm(best - seed)
        self.last_branch = int(best_bid)
        self.q_prev = best.copy()
        return best
