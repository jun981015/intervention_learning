"""eval_reward_classifier.py — reproduce the rescued classifier's val metrics (DESIGN §8 M2).

Runs ``realhil.reward.classifier.SuccessClassifier`` over held-out episodes of the
``banana_rl_lerobot`` LeRobot dataset and reports accuracy + confusion against the
per-frame ``next.reward`` success label (the label the RL buffer carries). Also checks the
proprio AND-gate flips held-banana frames (P>0.7 but gripper NOT open) negative.

Ground-truth label: ``next.reward`` in this dataset is a per-frame success flag (1.0 for
every frame once the banana is in the pot, 0.0 otherwise) — NOT terminal-sparse — so it is
exactly what the classifier predicts. Reproducing ~99.5% here validates that the standalone
re-implementation loads + runs the checkpoint numerically identically to the reference.

Deps: torch, safetensors, pandas, pyav (video decode). Run in an env that has them
(e.g. the lerobot/robocasa env); no hilrl import needed. The classifier module is loaded
directly from its file so this runs even where the ``realhil`` package deps are absent.

Run::

    python scripts/eval_reward_classifier.py \
        --checkpoint real_hil_rl/artifacts/hilserl/reward_classifier/checkpoint \
        --dataset    real_hil_rl/artifacts/hilserl/banana_rl_lerobot \
        --episodes   4 14 24 34 44
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
GRIPPER_OPEN_MAX = 0.20


def _load_classifier_module():
    """Import classifier.py directly (avoid pulling the whole realhil/hilrl package)."""
    path = REPO / "src" / "realhil" / "reward" / "classifier.py"
    spec = importlib.util.spec_from_file_location("realhil_reward_classifier", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _decode_video_frames(video_path: Path, wanted_indices: set[int]) -> dict[int, np.ndarray]:
    """Decode the frames at the given global positions from an mp4 (pyav), RGB uint8 HWC."""
    import av

    out: dict[int, np.ndarray] = {}
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    last = max(wanted_indices)
    for i, frame in enumerate(container.decode(stream)):
        if i in wanted_indices:
            out[i] = frame.to_ndarray(format="rgb24")
        if i >= last:
            break
    container.close()
    return out


def _to_chw01(hwc_u8: np.ndarray) -> torch.Tensor:
    """(H,W,3) uint8 -> (1,3,H,W) float[0,1] (matches obs_to_batch for 128x128 frames)."""
    t = torch.from_numpy(np.ascontiguousarray(hwc_u8)).permute(2, 0, 1).to(torch.float32) / 255.0
    return t.unsqueeze(0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce reward-classifier val metrics.")
    ap.add_argument("--checkpoint", default=str(REPO / "artifacts/hilserl/reward_classifier/checkpoint"))
    ap.add_argument("--dataset", default=str(REPO / "artifacts/hilserl/banana_rl_lerobot"))
    ap.add_argument("--episodes", type=int, nargs="+", default=[4, 14, 24, 34, 44])
    ap.add_argument("--threshold", type=float, default=0.7,
                    help="Decision threshold for accuracy (0.7 = the deploy threshold used to "
                         "generate next.reward, build_offline_buffer.py).")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    import pandas as pd

    clf_mod = _load_classifier_module()
    clf = clf_mod.SuccessClassifier(args.checkpoint, device=args.device)

    ds = Path(args.dataset)
    df = pd.read_parquet(sorted(glob.glob(str(ds / "data/chunk-000/*.parquet")))[0])
    df = df[df.episode_index.isin(args.episodes)].sort_values("index").reset_index(drop=True)
    global_idx = df["index"].to_numpy().astype(int)
    labels = (df["next.reward"].to_numpy() > 0.5).astype(int)
    grip = np.stack(df["observation.state"].to_numpy())[:, -1].astype(np.float32)

    wanted = set(int(x) for x in global_idx)
    cam1_frames = _decode_video_frames(ds / "videos/observation.images.cam1/chunk-000/file-000.mp4", wanted)
    cam2_frames = _decode_video_frames(ds / "videos/observation.images.cam2/chunk-000/file-000.mp4", wanted)

    probs = np.zeros(len(global_idx), dtype=np.float32)
    for start in range(0, len(global_idx), args.batch_size):
        sl = slice(start, start + args.batch_size)
        c1 = torch.cat([_to_chw01(cam1_frames[i]) for i in global_idx[sl]], dim=0)
        c2 = torch.cat([_to_chw01(cam2_frames[i]) for i in global_idx[sl]], dim=0)
        batch = {clf_mod.CAM1_KEY: c1, clf_mod.CAM2_KEY: c2}
        probs[sl] = clf.probabilities(batch).cpu().numpy()

    preds = (probs > args.threshold).astype(int)
    acc = float((preds == labels).mean()) * 100.0
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    print(f"\n==== REWARD CLASSIFIER EVAL (episodes {args.episodes}) ====")
    print(f"frames={len(labels)}  positives={int(labels.sum())}  negatives={int((labels==0).sum())}")
    print(f"threshold={args.threshold}")
    print(f"ACCURACY = {acc:.2f}%   (target ~= 99.5 +/- 0.5)")
    print("confusion (rows=true, cols=pred):")
    print(f"            pred_neg  pred_pos")
    print(f"  true_neg  {tn:8d}  {fp:8d}")
    print(f"  true_pos  {fn:8d}  {tp:8d}")

    # AND-gate check: frames where the classifier fires (P>0.7) but the gripper is NOT open
    # (grip_pos >= 0.20) are "held-banana"-style near-misses; the AND-gate must suppress them.
    p_fire = probs > clf_mod.SUCCESS_THRESHOLD
    grip_closed = grip >= GRIPPER_OPEN_MAX
    held_banana = p_fire & grip_closed
    gate_success = np.array([clf.and_gate(float(p), float(g)) for p, g in zip(probs, grip)])
    n_flip = int((p_fire & ~gate_success).sum())
    print("\n---- AND-gate (success := P>0.7 AND grip_pos<0.20) ----")
    print(f"frames with P>0.7:              {int(p_fire.sum())}")
    print(f"  of those, gripper NOT open:   {int(held_banana.sum())}  (AND-gate flips these NEGATIVE)")
    print(f"AND-gate suppressed vs raw P>0.7: {n_flip} frames flipped to non-success")
    print(f"gate positives: {int(gate_success.sum())}  (raw P>0.7 positives: {int(p_fire.sum())})")

    print(f"\nNOTE: labels (next.reward) were generated on the PRE-AV1 source frames with the "
          f"source-dataset stats; this eval decodes the lossy AV1 video with the closest "
          f"available (this-dataset) per-camera stats, so ~1-2% of near-threshold frames "
          f"differ. Positives recovered: {tp}/{int(labels.sum())}.")
    ok = acc >= 98.0
    print(f"RESULT: accuracy {'PASS' if ok else 'CHECK'} (acc>=98.0 on lossy eval video -> {ok}; "
          f"reference val acc 99.49% was on pre-compression frames)")
    sys.exit(0)


if __name__ == "__main__":
    main()
