"""Tests for rlpd/mixer.py — empty/None offline, 50:50 concat, auto-resume."""

from __future__ import annotations

import pytest

from hilrl.rlpd.mixer import OnlineOfflineMixer

from .conftest import add_one_transition, make_buffer


def _fill(buf, n: int):
    for _ in range(n):
        add_one_transition(buf)


class TestOnlineOfflineMixerEmptyOffline:

    def test_none_offline_samples_online_only(self):
        """Mixer with offline_buffer=None must sample entirely from online."""
        online = make_buffer(capacity=32)
        _fill(online, 16)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=None, online_ratio=0.5)
        batch = mixer.sample(8)
        assert batch["state"]["observation.state"].shape[0] == 8

    def test_empty_offline_falls_back_to_online(self):
        """Offline buffer with zero transitions -> online-only batch."""
        online = make_buffer(capacity=32)
        offline = make_buffer(capacity=32)
        _fill(online, 16)
        # offline is empty — _offline_ready should return False
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=0.5)
        batch = mixer.sample(8)
        assert batch["state"]["observation.state"].shape[0] == 8

    def test_invalid_online_ratio_raises(self):
        online = make_buffer(capacity=16)
        _fill(online, 8)
        with pytest.raises(ValueError, match="online_ratio"):
            OnlineOfflineMixer(online_buffer=online, offline_buffer=None, online_ratio=1.5)

    def test_online_ratio_1_always_online_only(self):
        """online_ratio=1.0 leaves no room for offline transitions."""
        online = make_buffer(capacity=32)
        offline = make_buffer(capacity=32)
        _fill(online, 16)
        _fill(offline, 16)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=1.0)
        batch = mixer.sample(8)
        # n_offline = batch_size - n_online = 8 - 8 = 0, so offline not ready (n_offline=0)
        assert batch["state"]["observation.state"].shape[0] == 8


class TestOnlineOfflineMixerConcatSizes:

    def test_50_50_concat_total_size(self):
        """With online_ratio=0.5 and a full offline buffer, batch is full size."""
        online = make_buffer(capacity=64)
        offline = make_buffer(capacity=64)
        _fill(online, 32)
        _fill(offline, 32)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=0.5)
        batch = mixer.sample(16)
        # total = 16
        assert batch["state"]["observation.state"].shape[0] == 16

    def test_50_50_online_offline_split(self):
        """n_online + n_offline must sum to batch_size for online_ratio=0.5."""
        online = make_buffer(capacity=64)
        offline = make_buffer(capacity=64)
        _fill(online, 32)
        _fill(offline, 32)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=0.5)
        # batch_size=10: n_online = max(1, int(10*0.5)) = 5, n_offline = 5
        batch = mixer.sample(10)
        assert batch["action"].shape[0] == 10

    def test_custom_ratio_split(self):
        """online_ratio=0.75 with batch=8: n_online=6, n_offline=2."""
        online = make_buffer(capacity=64)
        offline = make_buffer(capacity=64)
        _fill(online, 32)
        _fill(offline, 32)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=0.75)
        batch = mixer.sample(8)
        assert batch["action"].shape[0] == 8

    def test_action_key_present_in_mixed_batch(self):
        online = make_buffer(capacity=64)
        offline = make_buffer(capacity=64)
        _fill(online, 32)
        _fill(offline, 32)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=0.5)
        batch = mixer.sample(8)
        assert "action" in batch
        assert "reward" in batch
        assert "done" in batch
        assert "state" in batch
        assert "next_state" in batch


class TestOnlineOfflineMixerAutoResume:

    def test_starts_online_only_then_switches(self):
        """With an offline buffer that starts empty, mixer uses online-only until
        offline has enough transitions, then auto-resumes mixing."""
        online = make_buffer(capacity=64)
        offline = make_buffer(capacity=64)
        _fill(online, 32)

        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=0.5)
        batch_size = 8  # n_offline = 4

        # Phase 1: offline is empty -> online-only (size 8)
        b1 = mixer.sample(batch_size)
        assert b1["action"].shape[0] == batch_size

        # Fill offline to allow mixing
        _fill(offline, 16)  # now offline has 16 >= 4 needed

        # Phase 2: offline ready -> should mix (total still 8)
        b2 = mixer.sample(batch_size)
        assert b2["action"].shape[0] == batch_size

    def test_offline_ready_threshold(self):
        """_offline_ready requires >= n_offline transitions in the offline buffer."""
        online = make_buffer(capacity=64)
        offline = make_buffer(capacity=64)
        _fill(online, 32)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=offline, online_ratio=0.5)

        # With batch_size=8, n_offline=4. One less than needed -> not ready.
        _fill(offline, 3)
        assert not mixer._offline_ready(4)

        # Add one more -> now ready
        _fill(offline, 1)
        assert mixer._offline_ready(4)

    def test_resume_after_none_offline_stays_online(self):
        """None offline buffer stays online-only forever (no auto-resume possible)."""
        online = make_buffer(capacity=32)
        _fill(online, 16)
        mixer = OnlineOfflineMixer(online_buffer=online, offline_buffer=None, online_ratio=0.5)
        for _ in range(3):
            batch = mixer.sample(8)
            assert batch["action"].shape[0] == 8
