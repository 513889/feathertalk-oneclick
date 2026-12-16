# -*- coding: utf-8 -*-
"""Pause gate: detection, tail weights, and lookahead row replacement."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pause_gate import (  # noqa: E402
    LookaheadMask,
    Pause,
    PauseGate,
    alpha_for_target,
    blend_weight,
    detect_pauses,
    frame_actions,
    frame_rms,
    split_tune_val,
)


def _signal() -> np.ndarray:
    rms = np.ones(120, dtype=np.float64)
    rms[20:50] = 0.01  # 30-frame pause, edges are loud
    rms[80:95] = 0.01  # 15-frame dip: too short, and a breath-length closure
    return rms


def test_long_pause_kept_short_dip_dropped() -> None:
    pauses, threshold, _smooth = detect_pauses(_signal())
    assert threshold < 0.5
    assert len(pauses) == 1
    pause = pauses[0]
    assert pause.length >= 20
    assert 18 <= pause.start <= 24
    assert 46 <= pause.end <= 52


def test_tail_weights_release_before_resume() -> None:
    pause = Pause(0, 40)
    actions = frame_actions([pause], alpha=0.62)
    assert actions[2][0] == "ref"
    assert actions[6][0] == "ref"
    assert actions[40 - 8][0] == "blend"
    assert actions[40 - 8][2] == blend_weight(8, 0.62)
    assert actions[40 - 4][2] < actions[40 - 8][2]
    assert (40 - 1) not in actions
    assert 40 not in actions
    assert abs(actions[40 - 2][2] - 0.62 * 0.12) < 1e-6


def test_apply_blends_toward_early_reference() -> None:
    gate = PauseGate([Pause(0, 40)], alpha=1.0, n_frames=40)
    closed = np.zeros((4, 4, 3), np.uint8)
    open_mouth = np.full((4, 4, 3), 255, np.uint8)
    for frame in range(2, 7):
        out = gate.apply(frame, closed)
        assert np.array_equal(out, closed)
    blended = gate.apply(40 - 8, open_mouth)
    # Full alpha at distance 8 replaces the open crop with the closed reference.
    assert int(blended.mean()) == 0
    live = gate.apply(40 - 1, open_mouth)
    assert np.array_equal(live, open_mouth)


def test_alpha_targets_b_level() -> None:
    alpha = alpha_for_target(0.0307, 0.00183, target=0.0142)
    assert 0.4 < alpha < 0.85


def test_lookahead_replaces_only_post_resume_rows() -> None:
    features = np.arange(30 * 2, dtype=np.float32).reshape(30, 2, 1)
    mask = LookaheadMask([Pause(0, 20)], features, half_window=10)
    assert not mask.affects(10)
    assert mask.affects(12)  # 20 - 9
    assert not mask.affects(20)
    masked = mask.maybe_mask(features, 12, 10)
    silence = features[10]  # middle of [0, 20)
    assert np.allclose(masked[20], silence)
    assert np.allclose(masked[12], features[12])
    assert np.allclose(mask.maybe_mask(features, 10, 10), features)


def test_overlap_split_and_rms_hop() -> None:
    tune, val = split_tune_val([Pause(0, 25), Pause(int(400 * 25), int(401 * 25))])
    assert len(tune) == 1 and tune[0].start == 0
    assert len(val) == 1
    samples = np.zeros(16000, dtype=np.float64)
    samples[:640] = 1.0
    env = frame_rms(samples, 16000, 4, fps=25)
    assert env[0] > 0.9
    assert env[1] < 0.1
