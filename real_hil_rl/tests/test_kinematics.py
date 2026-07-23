"""M1 FK / 7D rotation-delta unit tests (CONTRACTS §1.1).

Numpy-only (matches the gateway dependency envelope). Validates:
  * axis-angle <-> rotmat round-trips (incl. the near-0 and near-pi singular cases);
  * FK returns proper (orthonormal, det=+1) rotations;
  * axis_angle_delta round-trips: FK_rot(qa) @ exp(delta) == FK_rot(qb);
  * executed_delta position == (FK_pos(qb) - FK_pos(qa)) / step_size;
  * (if scipy is importable) FK + rotvec match scipy's Rotation to sub-micro tolerance.

The "position matches the original 4D dataset actions" check lives in
``scripts/check_fk_vs_dataset.py`` (needs pyarrow to read the parquet) — run it in the
lerobot/system env; it is not a pytest because the dataset root is env-specific.
"""

import numpy as np
import pytest

from realhil import kinematics as K

_HAVE_FIXED = K._FIXED is not None
_needs_urdf = pytest.mark.skipif(not _HAVE_FIXED, reason="UR kinematics yaml unavailable")

RNG = np.random.default_rng(0)


def _rand_q():
    return RNG.uniform(-np.pi, np.pi, size=6)


def test_axis_angle_roundtrip_general():
    for _ in range(200):
        rv = RNG.uniform(-1, 1, size=3)
        rv = rv / (np.linalg.norm(rv) + 1e-12) * RNG.uniform(0.0, 3.0)
        R = K.axis_angle_to_rotmat(rv)
        rv2 = K.rotmat_to_axis_angle(R)
        # Compare via the rotation they induce (axis-angle is 2pi-ambiguous at extremes).
        assert np.allclose(K.axis_angle_to_rotmat(rv2), R, atol=1e-9)


def test_axis_angle_roundtrip_singular():
    # angle -> 0
    R0 = K.axis_angle_to_rotmat(np.array([1e-10, 0, 0]))
    assert np.allclose(K.rotmat_to_axis_angle(R0), 0.0, atol=1e-8)
    # angle -> pi about each principal axis
    for axis in np.eye(3):
        R = K.axis_angle_to_rotmat(axis * np.pi)
        rv = K.rotmat_to_axis_angle(R)
        assert np.allclose(K.axis_angle_to_rotmat(rv), R, atol=1e-7)


@_needs_urdf
def test_fk_rotation_is_proper():
    for _ in range(50):
        T = K.fk(_rand_q())
        Rm = T[:3, :3]
        assert np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(Rm), 1.0, atol=1e-9)
        assert np.allclose(T[3], [0, 0, 0, 1])


@_needs_urdf
def test_axis_angle_delta_roundtrip():
    for _ in range(100):
        qa, qb = _rand_q(), _rand_q()
        d = K.axis_angle_delta(qa, qb)
        Ra = K.fk(qa)[:3, :3]
        Rb = K.fk(qb)[:3, :3]
        assert np.allclose(Ra @ K.axis_angle_to_rotmat(d), Rb, atol=1e-9)


@_needs_urdf
def test_executed_delta_position_and_shape():
    qa, qb = _rand_q(), _rand_q()
    step, rot_step = 0.05, 0.12
    a = K.executed_delta(qa, qb, step_size=step, rot_step_size=rot_step, gripper_class=2.0)
    assert a.shape == (7,) and a.dtype == np.float32
    pa, pb = K.fk(qa)[:3, 3], K.fk(qb)[:3, 3]
    assert np.allclose(a[:3], (pb - pa) / step, atol=1e-6)
    assert np.allclose(a[3:6], K.axis_angle_delta(qa, qb) / rot_step, atol=1e-6)
    assert a[6] == 2.0


@_needs_urdf
def test_matches_scipy_if_available():
    scipy_spatial = pytest.importorskip("scipy.spatial.transform")
    Rotation = scipy_spatial.Rotation
    for _ in range(50):
        qa, qb = _rand_q(), _rand_q()
        Ta, Tb = K.fk(qa), K.fk(qb)
        # rotvec of body-frame relative rotation vs scipy
        dR = Ta[:3, :3].T @ Tb[:3, :3]
        ref = Rotation.from_matrix(dR).as_rotvec()
        got = K.rotmat_to_axis_angle(dR)
        assert np.allclose(K.axis_angle_to_rotmat(got), K.axis_angle_to_rotmat(ref), atol=1e-9)
