"""M0 skeleton sanity — the package imports and the frozen 7D contract constants hold.

These are the only tests that should PASS at M0 (everything else is NotImplementedError
stubs for M1-M7). They guard the frozen action/obs contract from accidental drift.
"""

import realhil


def test_action_space_is_7d():
    assert realhil.ACTION_DIM == 7
    assert realhil.CONTINUOUS_ACTION_DIM == 6
    assert realhil.DISCRETE_DIMENSION_INDEX == -1


def test_frozen_scalars():
    assert realhil.STATE_DIM == 7
    assert realhil.STEP_SIZE == 0.05
    assert realhil.CONTROL_HZ == 30
    assert realhil.IMAGE_HW == (128, 128)


def test_stub_modules_import():
    # Import-safe: no module-load-time heavy/sim/ros deps in the stubs.
    import realhil.config  # noqa: F401
    import realhil.kinematics  # noqa: F401
    import realhil.env.gateway_client  # noqa: F401
    import realhil.env.ur7e_env  # noqa: F401
    import realhil.env.obs  # noqa: F401
    import realhil.env.wrappers  # noqa: F401
    import realhil.reward.classifier  # noqa: F401
    import realhil.run.actor  # noqa: F401
    import realhil.run.learner  # noqa: F401
