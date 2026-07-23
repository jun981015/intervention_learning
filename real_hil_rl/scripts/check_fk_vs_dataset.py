"""check_fk_vs_dataset.py — verify realhil FK reproduces the rescued 4D dataset actions.

The rescued ``banana_rl_lerobot`` dataset's ``action[:3]`` column was built by
``artifacts/hilserl/build_offline_buffer.py`` as ``FK(state[:6]) position delta / 0.05``.
This script recomputes that quantity with ``realhil.kinematics`` (the numpy FK port) and
asserts they match to sub-micrometre tolerance — the "position matches original 4D
actions" M1 verify. Reads joints + actions straight from the parquet (pyarrow), so it
needs neither lerobot nor scipy.

Run (any env with numpy + pyarrow + pyyaml + the UR kinematics yaml)::

    python real_hil_rl/scripts/check_fk_vs_dataset.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pyarrow.parquet as pq

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))
from realhil.kinematics import fk_batch  # noqa: E402

STEP_SIZE = 0.05
PARQUET = os.path.join(os.path.dirname(_HERE), "artifacts", "hilserl",
                       "banana_rl_lerobot", "data", "chunk-000", "file-000.parquet")


def main() -> int:
    t = pq.read_table(PARQUET)
    ei = t.column("episode_index").to_numpy()
    states = np.array(t.column("observation.state").to_pylist(), dtype=float)  # (N,7)
    actions = np.array(t.column("action").to_pylist(), dtype=float)            # (N,4)

    max_err = 0.0
    for e in np.unique(ei):
        idx = np.where(ei == e)[0]
        pos = fk_batch(states[idx][:, :6])[:, :3, 3]
        my_delta = np.zeros((len(idx), 3))
        my_delta[:-1] = np.diff(pos, axis=0) / STEP_SIZE
        # dataset action[:3] is the same quantity (last frame is 0 in both).
        err = np.abs(my_delta - actions[idx][:, :3]).max()
        max_err = max(max_err, err)

    print(f"[check] frames={len(states)} episodes={len(np.unique(ei))}")
    print(f"[check] max |realhil-FK pos-delta  -  dataset action[:3]| = {max_err:.3e}")
    ok = max_err < 1e-5
    print("[check] PASS" if ok else "[check] FAIL (tolerance 1e-5)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
