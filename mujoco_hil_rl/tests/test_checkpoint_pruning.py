"""Tests for run/learner.py ``_prune_old_checkpoints`` numeric-order pruning."""

from __future__ import annotations

from hilrl.run.learner import _prune_old_checkpoints


def _make_ckpt_dirs(root, names):
    """Create empty checkpoint subdirs named ``names`` under ``root``."""
    for name in names:
        (root / name).mkdir()


def test_keeps_newest_n_by_numeric_order(tmp_path):
    """Mixed-width numbered dirs are pruned by INT value, not lexicographic order."""
    # Lexicographically "100" < "9", but numerically 100 > 9: numeric order must win.
    names = ["9", "10", "100", "1000"]
    _make_ckpt_dirs(tmp_path, names)

    _prune_old_checkpoints(tmp_path, keep_last=2)

    remaining = {d.name for d in tmp_path.iterdir() if d.is_dir()}
    # Newest two numerically are 100 and 1000.
    assert remaining == {"100", "1000"}


def test_zero_padded_and_unpadded_mixed(tmp_path):
    """Zero-padded and unpadded names sort by their integer value together."""
    names = ["00000001", "00000050", "200", "00001000"]
    _make_ckpt_dirs(tmp_path, names)

    _prune_old_checkpoints(tmp_path, keep_last=2)

    remaining = {d.name for d in tmp_path.iterdir() if d.is_dir()}
    # Numeric values: 1, 50, 200, 1000 -> keep 200 and 1000.
    assert remaining == {"200", "00001000"}


def test_skips_last_marker(tmp_path):
    """The non-numeric ``last`` marker dir is never pruned."""
    _make_ckpt_dirs(tmp_path, ["1", "2", "3", "last"])

    _prune_old_checkpoints(tmp_path, keep_last=1)

    remaining = {d.name for d in tmp_path.iterdir() if d.is_dir()}
    # Newest numeric (3) kept; "last" always survives; 1 and 2 pruned.
    assert remaining == {"3", "last"}


def test_keep_last_zero_is_noop(tmp_path):
    """keep_last <= 0 disables pruning entirely."""
    names = ["1", "2", "3"]
    _make_ckpt_dirs(tmp_path, names)

    _prune_old_checkpoints(tmp_path, keep_last=0)

    remaining = {d.name for d in tmp_path.iterdir() if d.is_dir()}
    assert remaining == set(names)
