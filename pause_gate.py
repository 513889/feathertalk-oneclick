# -*- coding: utf-8 -*-
"""Pause-tail mouth gate for FeatherTalk inference.

Flag ``FT_PAUSE_GATE`` defaults off. When it is on, the last frames of a
long low-loudness run are blended toward this model's own closed-mouth
prediction from early in the same pause. Blending happens in the model
inner-crop (the uint8 prediction passed to the mouth paster).

``FT_PAUSE_LOOKAHEAD`` is a separate diagnostic. It does not change
``face_utils.py``. For frames in a pause tail it replaces audio-feature
rows at or after the resume frame with a real low-loudness row taken from
the middle of that same pause, then the stock gather function reads them.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

FPS = 25
MIN_PAUSE_FRAMES = 20
EDGE_FRAMES = 6
QUARTILE = 25.0
GAUSS_SIGMA = 1.5
REF_LO = 2
REF_HI = 6
TAIL_FRAMES = 8
# Distances before resume that still carry blend. Distance 1 is left at
# the live prediction so the release has finished one frame before resume.
RELEASE_SCALE = {8: 1.0, 7: 1.0, 6: 1.0, 5: 1.0, 4: 0.65, 3: 0.35, 2: 0.12}
RELEASE_MEAN = float(np.mean([RELEASE_SCALE[d] for d in (8, 7, 6, 5, 4)]))
DEFAULT_ALPHA = 0.62
TARGET_OPEN = 0.0142
# Training-overlap ranges on the B timeline (seconds). Tuning only.
OVERLAP_RANGES_S = ((0.0, 55.0), (94.0, 157.0), (187.0, 210.0))


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def gate_enabled() -> bool:
    return _truthy(os.environ.get("FT_PAUSE_GATE", "0"))


def lookahead_enabled() -> bool:
    return _truthy(os.environ.get("FT_PAUSE_LOOKAHEAD", "0"))


def configured_alpha() -> float:
    raw = (os.environ.get("FT_PAUSE_GATE_ALPHA") or "").strip()
    if not raw:
        return DEFAULT_ALPHA
    try:
        alpha = float(raw)
    except ValueError:
        return DEFAULT_ALPHA
    return float(np.clip(alpha, 0.0, 1.0))


def read_wav_mono(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sample_rate = sf.read(path, always_2d=False)
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples, int(sample_rate)


def frame_rms(samples: np.ndarray, sample_rate: int, n_frames: int, fps: int = FPS) -> np.ndarray:
    """Left-aligned per-frame RMS. One frame starts at i * sr / fps."""
    env = np.zeros(int(n_frames), dtype=np.float64)
    if n_frames <= 0 or sample_rate <= 0 or len(samples) == 0:
        return env
    hop = float(sample_rate) / float(fps)
    win = max(1, int(round(hop)))
    last = len(samples)
    for i in range(int(n_frames)):
        start = int(round(i * hop))
        stop = min(last, start + win)
        if stop <= start:
            break
        segment = samples[start:stop]
        env[i] = float(np.sqrt(np.mean(segment * segment) + 1e-12))
    return env


def gaussian_smooth(values: np.ndarray, sigma: float = GAUSS_SIGMA) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0 or sigma <= 0:
        return values.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


@dataclass(frozen=True)
class Pause:
    start: int
    end: int  # resume frame, exclusive

    @property
    def length(self) -> int:
        return self.end - self.start

    def start_s(self, fps: int = FPS) -> float:
        return self.start / float(fps)

    def end_s(self, fps: int = FPS) -> float:
        return self.end / float(fps)

    def overlaps_training(self) -> bool:
        start_s = self.start_s()
        end_s = self.end_s()
        for left, right in OVERLAP_RANGES_S:
            if end_s > left and start_s < right:
                return True
        return False


def detect_pauses(
    rms: np.ndarray,
    *,
    min_frames: int = MIN_PAUSE_FRAMES,
    edge: int = EDGE_FRAMES,
    quartile: float = QUARTILE,
    sigma: float = GAUSS_SIGMA,
) -> tuple[list[Pause], float, np.ndarray]:
    """Long low-loudness runs.

    A frame is low when gaussian-smoothed RMS (sigma 1.5 frames) is at or
    below the clip's lowest quartile. A pause is a low run of at least 20
    frames with ``edge`` higher-loudness frames on both sides.

    Breaths and soft speech that stay in that quartile for >= 20 frames are
    pauses, matching the 46-pause review set. A rise above the quartile
    splits the run, so a soft phrase that becomes audible ends the pause.
    Closures shorter than 20 frames (typical ㄅㄆㄇ bursts) are not pauses.
    """
    smooth = gaussian_smooth(rms, sigma)
    if len(smooth) == 0:
        return [], 0.0, smooth
    threshold = float(np.percentile(smooth, quartile))
    low = smooth <= threshold
    pauses: list[Pause] = []
    index = 0
    total = len(low)
    while index < total:
        if not low[index]:
            index += 1
            continue
        stop = index
        while stop < total and low[stop]:
            stop += 1
        if stop - index >= min_frames:
            left_ok = index >= edge and not bool(low[index - edge : index].any())
            right_ok = stop + edge <= total and not bool(low[stop : stop + edge].any())
            if left_ok and right_ok:
                pauses.append(Pause(index, stop))
        index = stop
    return pauses, threshold, smooth


def blend_weight(distance_before_resume: int, alpha: float) -> float:
    scale = RELEASE_SCALE.get(int(distance_before_resume), 0.0)
    return float(np.clip(alpha, 0.0, 1.0) * scale)


def frame_actions(pauses: list[Pause], alpha: float) -> dict[int, tuple]:
    """Map frame index -> ('ref', pause_id) or ('blend', pause_id, weight)."""
    actions: dict[int, tuple] = {}
    for pause_id, pause in enumerate(pauses):
        for frame in range(pause.start + REF_LO, pause.start + REF_HI + 1):
            actions[frame] = ("ref", pause_id)
        for distance, _scale in RELEASE_SCALE.items():
            frame = pause.end - distance
            if frame <= pause.start + REF_HI or frame < 0:
                continue
            weight = blend_weight(distance, alpha)
            if weight <= 0:
                continue
            actions[frame] = ("blend", pause_id, weight)
    return actions


def alpha_for_target(
    open_before: float,
    open_early: float,
    target: float = TARGET_OPEN,
    release_mean: float = RELEASE_MEAN,
) -> float:
    denom = float(release_mean) * (float(open_before) - float(open_early))
    if denom <= 1e-6:
        return 0.0
    return float(np.clip((float(open_before) - float(target)) / denom, 0.0, 1.0))


class PauseGate:
    """Streaming blend. Reference frames are stored; tail frames blend."""

    def __init__(self, pauses: list[Pause], alpha: float, n_frames: int):
        self.pauses = list(pauses)
        self.alpha = float(alpha)
        self.n_frames = int(n_frames)
        self.actions = frame_actions(self.pauses, self.alpha)
        self._refs: dict[int, list[np.ndarray]] = {}

    @classmethod
    def from_wav(cls, wav_path: str, n_frames: int, alpha: float | None = None) -> "PauseGate":
        samples, sample_rate = read_wav_mono(wav_path)
        rms = frame_rms(samples, sample_rate, n_frames)
        pauses, _threshold, _smooth = detect_pauses(rms)
        return cls(pauses, DEFAULT_ALPHA if alpha is None else alpha, n_frames)

    def apply(self, frame_index: int, prediction: np.ndarray) -> np.ndarray:
        action = self.actions.get(int(frame_index))
        if action is None:
            return prediction
        if action[0] == "ref":
            bucket = self._refs.setdefault(int(action[1]), [])
            if len(bucket) < (REF_HI - REF_LO + 1):
                bucket.append(np.asarray(prediction, dtype=np.float32))
            return prediction
        pause_id = int(action[1])
        weight = float(action[2])
        stored = self._refs.get(pause_id)
        if not stored:
            return prediction
        reference = np.mean(stored, axis=0)
        mixed = prediction.astype(np.float32) * (1.0 - weight) + reference * weight
        return np.clip(mixed, 0, 255).astype(np.uint8)


class LookaheadMask:
    """Replace post-resume feature rows while the current frame is still in the tail.

    The stock window is ``[index - half, index + half)``, so with half=10 the
    model sees nine future frames. Those future rows are swapped only for
    frames in ``[resume - (half - 1), resume)``.
    """

    def __init__(self, pauses: list[Pause], features: np.ndarray, half_window: int = 10):
        self.pauses = list(pauses)
        self.features = features
        self.half_window = int(half_window)
        self._by_frame: dict[int, tuple[int, int]] = {}
        reach = max(1, self.half_window - 1)
        for pause in self.pauses:
            silence_index = pause.start + pause.length // 2
            for frame in range(pause.end - reach, pause.end):
                if frame < 0:
                    continue
                self._by_frame[frame] = (pause.end, silence_index)

    @classmethod
    def from_wav(cls, wav_path: str, features: np.ndarray, half_window: int = 10) -> "LookaheadMask":
        samples, sample_rate = read_wav_mono(wav_path)
        rms = frame_rms(samples, sample_rate, int(features.shape[0]))
        pauses, _threshold, _smooth = detect_pauses(rms)
        return cls(pauses, features, half_window)

    def affects(self, frame_index: int) -> bool:
        return int(frame_index) in self._by_frame

    def maybe_mask(self, features: np.ndarray, frame_index: int, half_window: int) -> np.ndarray:
        spec = self._by_frame.get(int(frame_index))
        if spec is None:
            return features
        resume, silence_index = spec
        half = int(half_window)
        left = int(frame_index) - half
        right = int(frame_index) + half
        masked = np.array(features, copy=True)
        silence = np.array(features[int(np.clip(silence_index, 0, len(features) - 1))], copy=True)
        start = max(0, left, int(resume))
        stop = min(len(features), right)
        if start < stop:
            masked[start:stop] = silence
        return masked


def split_tune_val(pauses: list[Pause]) -> tuple[list[Pause], list[Pause]]:
    """Overlapping training regions stay in tuning. The rest is validation."""
    tune: list[Pause] = []
    val: list[Pause] = []
    for pause in pauses:
        if pause.overlaps_training():
            tune.append(pause)
        else:
            val.append(pause)
    return tune, val
