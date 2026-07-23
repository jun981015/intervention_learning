"""check_byteparity.py — assert demos.pt images are TRUNCATION-based (CONTRACTS §2).

Decodes a few frames from the source LeRobot dataset, applies the frozen truncation rule
``(x*255).to(uint8)`` (no rounding — matches artifacts/hilserl/build_offline_buffer.py:117
and the M3 deploy obs path), and asserts they are BYTE-IDENTICAL to the frames stored in
demos.pt. A rounding-based converter would differ by 1 LSB on ~half the pixels.

Run in the lerobot venv::

    /home/theo_lab/lerobot/.venv/bin/python real_hil_rl/scripts/check_byteparity.py
"""

from __future__ import annotations

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
DEMOS = os.path.join(_ROOT, "data", "demos.pt")
DATASET = os.path.join(_ROOT, "artifacts", "hilserl", "banana_rl_lerobot")
CAMS = ["observation.images.cam1", "observation.images.cam2"]
SAMPLE_FRAMES = [0, 1, 100, 5000, 10000, 21523]


def truncate(t: torch.Tensor) -> torch.Tensor:
    return t.mul(255.0).clamp(0, 255).to(torch.uint8)


def main() -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    payload = torch.load(DEMOS, map_location="cpu", weights_only=False)
    ds = LeRobotDataset("theo/banana_in_pot_rl", root=DATASET)

    worst = 0
    n_px = 0
    for i in SAMPLE_FRAMES:
        f = ds[i]
        for cam in CAMS:
            ref = truncate(f[cam])                    # truncation reference
            got = payload["states"][cam][i]           # stored in demos.pt
            diff = (ref.to(torch.int16) - got.to(torch.int16)).abs()
            worst = max(worst, int(diff.max()))
            n_px += diff.numel()
    ok = worst == 0
    print(f"[byteparity] checked {len(SAMPLE_FRAMES)} frames x {len(CAMS)} cams "
          f"({n_px} pixels); max |demos.pt - truncation-ref| = {worst}")
    print("[byteparity] PASS (byte-identical, truncation-based)" if ok
          else "[byteparity] FAIL — demos.pt images are NOT truncation-based")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
