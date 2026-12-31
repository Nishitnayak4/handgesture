"""
Hand Gesture Music Studio (Separate Page — MediaPipe AI + Live Synth)
=====================================================================
Real-time soundtrack & music controller driven by your hands using pure
NumPy audio synthesis + sounddevice (zero external sample files needed!).

Controls:
  LEFT HAND (Bass & Beat):
    Move UP / DOWN       -> Bass Volume & Sub-Filter Punch
    Move LEFT / RIGHT    -> Chord Root Note (C -> Ab -> Eb -> Bb)
    Pinch Thumb + Index  -> Toggle Beat Play / Pause

  RIGHT HAND (Auto-Tune Melody):
    Move LEFT / RIGHT    -> Pitch across 2 octaves (vertical scale grid!)
    Move UP / DOWN       -> Melody Volume & Brightness
    Pinch Thumb + Index  -> Toggle Auto-Tune ON / OFF

  Keyboard & Clickable Bottom Bar:
    Space     : Beat ON / OFF
    B         : Cycle Beat Style (TRAP / LO-FI / HOUSE)
    A         : Toggle Auto-Tune ON / OFF
    T         : Cycle Scale (Trap Minor / Pentatonic / Lo-Fi / Major / Phrygian)
    [ / ]     : BPM Down / Up (70 - 160)
    1 / 2     : Mute/Unmute Bass / Melody
    D         : Toggle hand skeleton
    M         : Toggle mirror flip
    Q / Esc   : Quit
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import threading
import time
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

try:
    import sounddevice as sd
    HAS_AUDIO = True
except ImportError:
    HAS_AUDIO = False

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


# ---------------------------------------------------------------------------
# Music Theory: Scales, Notes & Beat Patterns
# ---------------------------------------------------------------------------

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Scale intervals in semitones relative to root C
SCALES: List[Tuple[str, List[int]]] = [
    ("Trap Minor", [0, 2, 3, 5, 7, 8, 10]),
    ("Pentatonic", [0, 3, 5, 7, 10]),
    ("Lo-Fi Chill", [0, 2, 3, 7, 9, 10]),
    ("Major Pop", [0, 2, 4, 5, 7, 9, 11]),
    ("Phrygian", [0, 1, 3, 5, 7, 8, 10]),
]

# 4 bass chord roots (MIDI notes in octave 1-2: C2, G#1, D#2, A#1)
BASS_ROOTS_MIDI = [36, 32, 39, 34]

# 16-step drum patterns (kick, snare, hihat)
BEAT_PRESETS: List[Tuple[str, List[int], List[int], List[int], int]] = [
    (
        "TRAP",
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0],  # kick
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # snare
        [1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1],  # hihat
        118,
    ),
    (
        "LO-FI",
        [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        86,
    ),
    (
        "HOUSE",
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        124,
    ),
]

DETECT_WIDTH = 480
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

# Studio colors (BGR)
ACCENT_CYAN_BGR = (245, 225, 45)
ACCENT_PURPLE_BGR = (240, 105, 190)
ACCENT_GREEN_BGR = (95, 235, 120)
ACCENT_AMBER_BGR = (60, 195, 255)
TEXT_WHITE_BGR = (245, 248, 250)
TEXT_MUTED_BGR = (175, 182, 192)
DARK_PANEL_BGR = (18, 20, 26)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def midi_to_name(midi_note: float) -> str:
    n = int(round(midi_note))
    octave = (n // 12) - 1
    return f"{NOTE_NAMES[n % 12]}{octave}"


def quantize_to_scale(raw_midi: float, intervals: List[int], base_root: int = 60) -> float:
    """Snap any MIDI pitch smoothly to the closest note in the active scale."""
    best = raw_midi
    best_dist = 999.0
    for octave_off in (-12, 0, 12, 24):
        for semi in intervals:
            cand = base_root + octave_off + semi
            d = abs(cand - raw_midi)
            if d < best_dist:
                best_dist = d
                best = float(cand)
    return best


# ---------------------------------------------------------------------------
# Real-Time NumPy Synthesizer (Bass + 16-Step Beat + Auto-Tune Melody + Echo)
# ---------------------------------------------------------------------------

class SynthAudioEngine:
    """Low-latency pure-NumPy synthesizer with stereo echo & soft limiter."""

    def __init__(self, sample_rate: int = 44100, block_size: int = 512) -> None:
        self.sr = sample_rate
        self.block_size = block_size
        self._lock = threading.Lock()

        # Playback parameters
        self.beat_playing: bool = True
        self.beat_preset_idx: int = 0
        self.bpm: int = BEAT_PRESETS[0][4]
        self.scale_idx: int = 0
        self.autotune_on: bool = True

        self.bass_muted: bool = False
        self.melody_muted: bool = False

        # Live hand-driven controls
        self.bass_level: float = 0.65       # 0..1
        self.bass_target_level: float = 0.65
        self.bass_root_idx: int = 0
        self.bass_active: bool = True
        self.bass_cutoff: float = 0.55      # 0..1 low-pass richness

        self.melody_target_midi: float = 67.0
        self.melody_curr_midi: float = 67.0
        self.melody_target_gain: float = 0.0
        self.melody_curr_gain: float = 0.0
        self.melody_brightness: float = 0.6
        self.current_note_name: str = "G4"
        self.current_bass_name: str = "C2"

        # Step sequencer state
        self.step_idx: int = 0
        self.samples_to_next_step: int = 0

        # Drum synthesis envelopes (elapsed sample counters, -1 = idle)
        self._kick_pos: int = -1
        self._kick_phase: float = 0.0
        self._snare_pos: int = -1
        self._hat_pos: int = -1
        self._bass_env: float = 0.0

        # Continuous oscillator phases
        self._bass_phase: float = 0.0
        self._mel_phase1: float = 0.0
        self._mel_phase2: float = 0.0
        self._bass_lp_state: float = 0.0

        # Lush stereo-style delay echo buffer (~270ms)
        delay_len = int(self.sr * 0.27)
        self._delay_buf = np.zeros(delay_len, dtype=np.float32)
        self._delay_idx: int = 0

        # UI visualizer ring buffer (latest 256 mono samples)
        self.vis_wave = np.zeros(256, dtype=np.float32)
        self._rng = np.random.default_rng(42)
        self._stream: Optional["sd.OutputStream"] = None

    def start(self) -> bool:
        if not HAS_AUDIO:
            return False
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sr,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
            return True
        except Exception as exc:
            print(f"[AUDIO WARNING] Could not open audio stream: {exc}")
            self._stream = None
            return False

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def cycle_beat_preset(self) -> str:
        with self._lock:
            self.beat_preset_idx = (self.beat_preset_idx + 1) % len(BEAT_PRESETS)
            name, _, _, _, default_bpm = BEAT_PRESETS[self.beat_preset_idx]
            self.bpm = default_bpm
            return f"BEAT: {name} ({self.bpm} BPM)"

    def cycle_scale(self) -> str:
        with self._lock:
            self.scale_idx = (self.scale_idx + 1) % len(SCALES)
            return f"SCALE: {SCALES[self.scale_idx][0]}"

    def toggle_beat(self) -> str:
        with self._lock:
            self.beat_playing = not self.beat_playing
            return f"BEAT: {'ON' if self.beat_playing else 'PAUSED'}"

    def toggle_autotune(self) -> str:
        with self._lock:
            self.autotune_on = not self.autotune_on
            return f"AUTO-TUNE: {'ON' if self.autotune_on else 'OFF'}"

    def adjust_bpm(self, delta: int) -> str:
        with self._lock:
            self.bpm = max(70, min(160, self.bpm + delta))
            return f"BPM: {self.bpm}"

    def render_block(self, frames: int) -> np.ndarray:
        """Synthesize one mono float32 block (safe to call from callback or tests!)."""
        out = np.zeros(frames, dtype=np.float32)

        with self._lock:
            beat_playing = self.beat_playing
            _, kicks, snares, hats, _ = BEAT_PRESETS[self.beat_preset_idx]
            bpm = self.bpm
            bass_muted = self.bass_muted
            melody_muted = self.melody_muted
            bass_root_midi = BASS_ROOTS_MIDI[self.bass_root_idx % len(BASS_ROOTS_MIDI)]
            bass_target_lvl = self.bass_target_level
            bass_cutoff = self.bass_cutoff
            mel_target_midi = self.melody_target_midi
            mel_target_gain = self.melody_target_gain
            mel_bright = self.melody_brightness
            autotune_on = self.autotune_on
            intervals = SCALES[self.scale_idx][1]

        # 16th-note duration in samples
        samples_per_step = max(256, int((60.0 / bpm) / 4.0 * self.sr))

        # Smooth melody pitch (classic crisp snap when Auto-Tune is ON)
        if autotune_on:
            snapped = quantize_to_scale(mel_target_midi, intervals, base_root=60)
            # Fast T-Pain-style snap glide
            self.melody_curr_midi += (snapped - self.melody_curr_midi) * 0.62
        else:
            self.melody_curr_midi += (mel_target_midi - self.melody_curr_midi) * 0.25

        self.current_note_name = midi_to_name(self.melody_curr_midi)
        self.current_bass_name = midi_to_name(bass_root_midi)

        self.bass_level += (bass_target_lvl - self.bass_level) * 0.18
        self.melody_curr_gain += (mel_target_gain - self.melody_curr_gain) * 0.20

        # 1) Step sequencer trigger check
        if beat_playing:
            remaining = frames
            offset = 0
            while remaining > 0:
                if self.samples_to_next_step <= 0:
                    s = self.step_idx
                    if kicks[s]:
                        self._kick_pos = 0
                        self._kick_phase = 0.0
                        self._bass_env = 1.0  # Sidechain-like 808 punch!
                    if snares[s]:
                        self._snare_pos = 0
                    if hats[s]:
                        self._hat_pos = 0
                    self.step_idx = (self.step_idx + 1) % 16
                    self.samples_to_next_step = samples_per_step
                step_chunk = min(remaining, self.samples_to_next_step)
                self.samples_to_next_step -= step_chunk
                offset += step_chunk
                remaining -= step_chunk

        t = np.arange(frames, dtype=np.float32)

        # 2) Synthesize Kick (punchy pitch-drop sine)
        if self._kick_pos >= 0:
            kick_len = int(self.sr * 0.26)
            if self._kick_pos < kick_len:
                idx = np.arange(self._kick_pos, self._kick_pos + frames, dtype=np.float32)
                valid = idx < kick_len
                p = idx / float(self.sr)
                freq = 46.0 + 118.0 * np.exp(-p * 26.0)
                phase_inc = (2.0 * math.pi * freq) / self.sr
                phases = self._kick_phase + np.cumsum(phase_inc)
                self._kick_phase = float(phases[-1])
                env = np.exp(-p * 11.5) * valid
                out += (np.tanh(np.sin(phases) * 1.9) * env * 0.56).astype(np.float32)
                self._kick_pos += frames
            else:
                self._kick_pos = -1

        # 3) Synthesize Snare (crisp noise + body tone)
        if self._snare_pos >= 0:
            snare_len = int(self.sr * 0.14)
            if self._snare_pos < snare_len:
                idx = np.arange(self._snare_pos, self._snare_pos + frames, dtype=np.float32)
                valid = idx < snare_len
                p = idx / float(self.sr)
                noise = self._rng.uniform(-1.0, 1.0, frames).astype(np.float32)
                body = np.sin(2.0 * math.pi * 185.0 * p) * np.exp(-p * 28.0)
                env = np.exp(-p * 22.0) * valid
                out += ((noise * 0.65 + body * 0.45) * env * 0.34).astype(np.float32)
                self._snare_pos += frames
            else:
                self._snare_pos = -1

        # 4) Synthesize Hi-Hat (tight metallic tick)
        if self._hat_pos >= 0:
            hat_len = int(self.sr * 0.045)
            if self._hat_pos < hat_len:
                idx = np.arange(self._hat_pos, self._hat_pos + frames, dtype=np.float32)
                valid = idx < hat_len
                p = idx / float(self.sr)
                noise = self._rng.uniform(-1.0, 1.0, frames).astype(np.float32)
                # Quick high-pass via diff
                hp = np.diff(noise, prepend=noise[0])
                env = np.exp(-p * 85.0) * valid
                out += (hp * env * 0.16).astype(np.float32)
                self._hat_pos += frames
            else:
                self._hat_pos = -1

        # 5) Synthesize 808 Bass line
        if not bass_muted and self.bass_level > 0.01:
            bass_freq = midi_to_hz(bass_root_midi)
            b_inc = (2.0 * math.pi * bass_freq) / self.sr
            b_phases = self._bass_phase + b_inc * (t + 1.0)
            self._bass_phase = float(b_phases[-1] % (2.0 * math.pi))
            # Sub sine + warm octave harmonic controlled by bass_cutoff
            raw_bass = np.sin(b_phases) + (0.28 * bass_cutoff) * np.sin(2.0 * b_phases)
            raw_bass = np.tanh(raw_bass * (1.2 + 0.9 * bass_cutoff))
            self._bass_env = max(0.32, self._bass_env * 0.97)
            out += (raw_bass * self.bass_level * self._bass_env * 0.34).astype(np.float32)

        # 6) Synthesize Auto-Tune Lead Melody + Echo
        mel_sig = np.zeros(frames, dtype=np.float32)
        if not melody_muted and self.melody_curr_gain > 0.005:
            m_freq = midi_to_hz(self.melody_curr_midi)
            m_inc1 = (2.0 * math.pi * m_freq) / self.sr
            m_inc2 = (2.0 * math.pi * m_freq * 1.004) / self.sr  # gentle lush detune
            ph1 = self._mel_phase1 + m_inc1 * (t + 1.0)
            ph2 = self._mel_phase2 + m_inc2 * (t + 1.0)
            self._mel_phase1 = float(ph1[-1] % (2.0 * math.pi))
            self._mel_phase2 = float(ph2[-1] % (2.0 * math.pi))
            # Warm vocal-ish synth: sine + soft triangle/harmonic
            wave = (
                0.62 * np.sin(ph1)
                + 0.25 * np.sin(ph2)
                + (0.18 * mel_bright) * np.sin(2.0 * ph1)
            )
            mel_sig = (wave * self.melody_curr_gain * 0.32).astype(np.float32)

        # Apply subtle echo delay to melody only (so drums/bass stay super tight!)
        d_len = len(self._delay_buf)
        d_idx = self._delay_idx
        if d_idx + frames <= d_len:
            delayed = self._delay_buf[d_idx : d_idx + frames].copy()
            self._delay_buf[d_idx : d_idx + frames] = mel_sig + delayed * 0.36
        else:
            part1 = d_len - d_idx
            delayed = np.concatenate([self._delay_buf[d_idx:], self._delay_buf[: frames - part1]])
            mixed = mel_sig + delayed * 0.36
            self._delay_buf[d_idx:] = mixed[:part1]
            self._delay_buf[: frames - part1] = mixed[part1:]
        self._delay_idx = (d_idx + frames) % d_len
        out += mel_sig + delayed * 0.34

        # Master soft limiter -> zero clipping
        out = np.tanh(out * 1.15).astype(np.float32)

        # Update visualizer waveform snapshot
        self.vis_wave = out[:: max(1, frames // 256)][:256].copy()
        return out

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        block = self.render_block(frames)
        outdata[:, 0] = block


# ---------------------------------------------------------------------------
# Hand Tracking Mapper (Left = Bass/Beat, Right = Auto-Tune Melody)
# ---------------------------------------------------------------------------

@dataclass
class StudioHandsResult:
    left_pts: Optional[np.ndarray] = None
    right_pts: Optional[np.ndarray] = None
    left_xy: Optional[Tuple[int, int]] = None
    right_xy: Optional[Tuple[int, int]] = None
    toast: Optional[str] = None


class StudioHandTracker:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.landmarker = None
        if model_path.is_file() and HAS_MEDIAPIPE:
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = 0
        self._left_pinched = False
        self._right_pinched = False
        self._last_toggle_left = 0.0
        self._last_toggle_right = 0.0
        self.mel_trail: Deque[Tuple[int, int]] = deque(maxlen=18)

    def close(self) -> None:
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass

    def _next_ts(self, now: float) -> int:
        ts = int(now * 1000.0)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def process(self, frame_bgr: np.ndarray, synth: SynthAudioEngine, now: Optional[float] = None) -> StudioHandsResult:
        if now is None:
            now = time.monotonic()
        res = StudioHandsResult()
        if self.landmarker is None:
            return res

        fh, fw = frame_bgr.shape[:2]
        if fw > DETECT_WIDTH:
            dh = max(1, int(fh * (DETECT_WIDTH / float(fw))))
            small = cv2.resize(frame_bgr, (DETECT_WIDTH, dh), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        detection = self.landmarker.detect_for_video(mp_img, self._next_ts(now))
        lms = detection.hand_landmarks or []

        # Assign hands by screen side: left half = BASS/BEAT, right half = MELODY/AUTO-TUNE
        left_lm = None
        right_lm = None
        for lm in lms:
            cx = float(lm[9].x)
            if cx < 0.50:
                if left_lm is None or cx < float(left_lm[9].x):
                    left_lm = lm
            else:
                if right_lm is None or cx > float(right_lm[9].x):
                    right_lm = lm

        # Left hand -> Bass root, volume/filter, pinch toggles Beat
        if left_lm is not None:
            pts = np.array([[p.x * fw, p.y * fh] for p in left_lm], dtype=np.float32)
            res.left_pts = np.round(pts).astype(np.int32)
            palm_x, palm_y = float(left_lm[9].x), float(left_lm[9].y)
            res.left_xy = (int(palm_x * fw), int(palm_y * fh))

            # Map X in [0.05..0.46] -> 4 chord root notes
            norm_lx = max(0.0, min(1.0, (palm_x - 0.05) / 0.41))
            root_idx = min(len(BASS_ROOTS_MIDI) - 1, int(norm_lx * len(BASS_ROOTS_MIDI)))
            # Map Y (top=loud/bright, bottom=soft/deep)
            bass_lvl = max(0.10, min(1.0, 1.08 - palm_y * 1.15))

            palm_size = float(np.linalg.norm(pts[9] - pts[0]))
            spread = float(np.linalg.norm(pts[4] - pts[8]))
            pinching = palm_size > 16.0 and spread < palm_size * 0.28
            cutoff = max(0.1, min(1.0, spread / max(1.0, palm_size * 1.4)))

            with synth._lock:
                synth.bass_root_idx = root_idx
                synth.bass_target_level = bass_lvl
                synth.bass_cutoff = cutoff

            if pinching and not self._left_pinched and (now - self._last_toggle_left) >= 0.75:
                self._last_toggle_left = now
                res.toast = synth.toggle_beat()
            self._left_pinched = pinching
        else:
            self._left_pinched = False

        # Right hand -> Auto-Tune Melody pitch, gain, brightness, pinch toggles Auto-Tune
        if right_lm is not None:
            pts = np.array([[p.x * fw, p.y * fh] for p in right_lm], dtype=np.float32)
            res.right_pts = np.round(pts).astype(np.int32)
            idx_x, idx_y = float(right_lm[8].x), float(right_lm[8].y)
            res.right_xy = (int(idx_x * fw), int(idx_y * fh))
            self.mel_trail.append(res.right_xy)

            # Map X in [0.52..0.95] -> 2 octaves (MIDI 60 C4 .. 84 C6)
            norm_rx = max(0.0, min(1.0, (idx_x - 0.52) / 0.43))
            raw_midi = 60.0 + norm_rx * 24.0
            gain = max(0.15, min(1.0, 1.08 - idx_y * 1.12))

            palm_size = float(np.linalg.norm(pts[9] - pts[0]))
            pinching = palm_size > 16.0 and float(np.linalg.norm(pts[4] - pts[8])) < palm_size * 0.28

            with synth._lock:
                synth.melody_target_midi = raw_midi
                synth.melody_target_gain = gain
                synth.melody_brightness = gain

            if pinching and not self._right_pinched and (now - self._last_toggle_right) >= 0.75:
                self._last_toggle_right = now
                res.toast = synth.toggle_autotune()
            self._right_pinched = pinching
        else:
            self._right_pinched = False
            with synth._lock:
                synth.melody_target_gain = 0.0
            if len(self.mel_trail) > 0:
                self.mel_trail.popleft()

        return res


# ---------------------------------------------------------------------------
# Futuristic Music Studio HUD & Clickable Control Bar
# ---------------------------------------------------------------------------

class StudioUI:
    def __init__(self, synth: SynthAudioEngine, tracker: StudioHandTracker) -> None:
        self.synth = synth
        self.tracker = tracker
        self.buttons: List[Tuple[str, Tuple[int, int, int, int]]] = []
        self.toast_text: str = ""
        self.toast_until: float = 0.0
        self.show_skeleton: bool = True

    def show_toast(self, text: str, duration: float = 1.4) -> None:
        self.toast_text = text
        self.toast_until = time.monotonic() + duration

    @staticmethod
    def _alpha_rect(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], alpha: float) -> None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = max(0, pt1[0]), max(0, pt1[1]), min(w, pt2[0]), min(h, pt2[1])
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        cv2.addWeighted(np.full_like(roi, color), alpha, roi, 1.0 - alpha, 0, roi)

    def handle_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for action, (bx1, by1, bx2, by2) in self.buttons:
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                self.run_action(action)
                return

    def run_action(self, action: str) -> None:
        if action == "TOGGLE_BEAT":
            self.show_toast(self.synth.toggle_beat())
        elif action == "CYCLE_BEAT":
            self.show_toast(self.synth.cycle_beat_preset())
        elif action == "TOGGLE_AUTOTUNE":
            self.show_toast(self.synth.toggle_autotune())
        elif action == "CYCLE_SCALE":
            self.show_toast(self.synth.cycle_scale())
        elif action == "BPM_DOWN":
            self.show_toast(self.synth.adjust_bpm(-5))
        elif action == "BPM_UP":
            self.show_toast(self.synth.adjust_bpm(5))
        elif action == "MUTE_BASS":
            with self.synth._lock:
                self.synth.bass_muted = not self.synth.bass_muted
                state = "MUTED" if self.synth.bass_muted else "ON"
            self.show_toast(f"BASS: {state}")
        elif action == "MUTE_MEL":
            with self.synth._lock:
                self.synth.melody_muted = not self.synth.melody_muted
                state = "MUTED" if self.synth.melody_muted else "ON"
            self.show_toast(f"MELODY: {state}")

    @staticmethod
    def _draw_skeleton(img: np.ndarray, pts: np.ndarray, color: Tuple[int, int, int]) -> None:
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 2, cv2.LINE_AA)
        for tip in (4, 8, 12, 16, 20):
            cv2.circle(img, tuple(int(v) for v in pts[tip]), 5, (255, 255, 255), -1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray, hands: StudioHandsResult, fps: float, now: Optional[float] = None) -> np.ndarray:
        if now is None:
            now = time.monotonic()
        out = frame.copy()
        h, w = out.shape[:2]
        mid_x = w // 2

        # Subtle center divider separating BASS (Left) and AUTO-TUNE MELODY (Right)
        cv2.line(out, (mid_x, 58), (mid_x, h - 102), (105, 115, 130), 1, cv2.LINE_AA)

        # --- Left Zone: 4 Bass Root Pillars ---
        root_x1 = int(w * 0.05)
        root_x2 = int(w * 0.46)
        col_w = max(1, (root_x2 - root_x1) // 4)
        for i, midi in enumerate(BASS_ROOTS_MIDI):
            cx1 = root_x1 + i * col_w
            cx2 = cx1 + col_w - 4
            is_active = i == self.synth.bass_root_idx
            alpha = 0.24 if is_active else 0.08
            col = ACCENT_PURPLE_BGR if is_active else (70, 70, 88)
            self._alpha_rect(out, (cx1, h - 148), (cx2, h - 106), col, alpha)
            lbl = midi_to_name(midi)
            cv2.putText(out, lbl, (cx1 + 8, h - 122), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_WHITE_BGR if is_active else TEXT_MUTED_BGR, 1, cv2.LINE_AA)

        # --- Right Zone: Subtle Vertical Auto-Tune Note Grid ---
        scale_name, intervals = SCALES[self.synth.scale_idx]
        rx1, rx2 = int(w * 0.52), int(w * 0.95)
        for semi in range(0, 25):
            if (semi % 12) in intervals:
                gx = rx1 + int((semi / 24.0) * (rx2 - rx1))
                cv2.line(out, (gx, 72), (gx, h - 110), (75, 95, 105), 1, cv2.LINE_AA)

        # Draw melody neon trail
        trail = list(self.tracker.mel_trail)
        for i in range(1, len(trail)):
            t = i / float(len(trail))
            thick = max(2, int(2 + 8 * t))
            col = (int(ACCENT_CYAN_BGR[0] * t), int(ACCENT_CYAN_BGR[1] * t), int(ACCENT_CYAN_BGR[2] * t))
            cv2.line(out, trail[i - 1], trail[i], col, thick, cv2.LINE_AA)

        # Draw tracked hands
        if self.show_skeleton:
            if hands.left_pts is not None:
                self._draw_skeleton(out, hands.left_pts, ACCENT_PURPLE_BGR)
            if hands.right_pts is not None:
                self._draw_skeleton(out, hands.right_pts, ACCENT_CYAN_BGR)

        if hands.left_xy is not None:
            cv2.circle(out, hands.left_xy, 14, ACCENT_PURPLE_BGR, 2, cv2.LINE_AA)
            cv2.putText(out, f"BASS {self.synth.current_bass_name}", (hands.left_xy[0] + 18, hands.left_xy[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, ACCENT_PURPLE_BGR, 2, cv2.LINE_AA)
        if hands.right_xy is not None:
            cv2.circle(out, hands.right_xy, 14, ACCENT_CYAN_BGR, 2, cv2.LINE_AA)
            cv2.putText(out, f"{self.synth.current_note_name}", (hands.right_xy[0] + 18, hands.right_xy[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.56, ACCENT_CYAN_BGR, 2, cv2.LINE_AA)

        # --- Top Bar: Title + Live Readouts + Live Waveform ---
        self._alpha_rect(out, (0, 0), (w, 54), DARK_PANEL_BGR, 0.84)
        beat_name = BEAT_PRESETS[self.synth.beat_preset_idx][0]
        at_tag = "ON" if self.synth.autotune_on else "OFF"
        title = f"MUSIC STUDIO  |  BASS: {self.synth.current_bass_name}  |  NOTE: {self.synth.current_note_name}  |  AT: {at_tag}  |  {beat_name} {self.synth.bpm} BPM"
        cv2.putText(out, title, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.49, TEXT_WHITE_BGR, 1, cv2.LINE_AA)

        fps_txt = f"{fps:4.1f} FPS"
        cv2.putText(out, fps_txt, (w - 86, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ACCENT_GREEN_BGR, 1, cv2.LINE_AA)

        # Side labels
        cv2.putText(out, "LEFT HAND: BASS (Pinch=Beat)", (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, ACCENT_PURPLE_BGR, 1, cv2.LINE_AA)
        cv2.putText(out, f"RIGHT HAND: MELODY / {scale_name} (Pinch=AutoTune)", (mid_x + 16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, ACCENT_CYAN_BGR, 1, cv2.LINE_AA)

        # --- Live Audio Waveform Strip + 16-Step Beat Sequencer ---
        seq_y = h - 98
        self._alpha_rect(out, (0, seq_y), (w, h), DARK_PANEL_BGR, 0.88)

        # Mini waveform on the right of the sequencer row
        wave = self.synth.vis_wave
        step_area_w = int(w * 0.72)
        wave_x1 = step_area_w + 18
        wave_x2 = w - 16
        wave_cy = seq_y + 22
        if wave_x2 - wave_x1 > 40:
            xs = np.linspace(wave_x1, wave_x2, len(wave)).astype(np.int32)
            ys = np.clip(wave_cy - wave * 24.0, seq_y + 4, seq_y + 40).astype(np.int32)
            pts_wave = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
            cv2.polylines(out, [pts_wave], False, ACCENT_CYAN_BGR, 2, cv2.LINE_AA)

        # 16-step beat indicator
        _, kicks, snares, _, _ = BEAT_PRESETS[self.synth.beat_preset_idx]
        curr_step = (self.synth.step_idx - 1) % 16
        sw = max(12, (step_area_w - 28) // 16)
        for i in range(16):
            sx1 = 14 + i * sw
            sx2 = sx1 + sw - 4
            sy1, sy2 = seq_y + 8, seq_y + 36
            if self.synth.beat_playing and i == curr_step:
                col = ACCENT_GREEN_BGR
            elif kicks[i]:
                col = ACCENT_PURPLE_BGR
            elif snares[i]:
                col = ACCENT_AMBER_BGR
            else:
                col = (44, 48, 58)
            cv2.rectangle(out, (sx1, sy1), (sx2, sy2), col, -1, cv2.LINE_AA)

        # --- Bottom Clickable Studio Buttons ---
        bar_y1, bar_y2 = h - 46, h - 8
        specs = [
            ("TOGGLE_BEAT", "Beat: ON" if self.synth.beat_playing else "Beat: OFF", self.synth.beat_playing),
            ("CYCLE_BEAT", f"Style: {beat_name}", False),
            ("TOGGLE_AUTOTUNE", f"AutoTune: {at_tag}", self.synth.autotune_on),
            ("CYCLE_SCALE", scale_name.split()[0], False),
            ("BPM_DOWN", "BPM -", False),
            ("BPM_UP", "BPM +", False),
            ("MUTE_BASS", "Bass OFF" if self.synth.bass_muted else "Bass ON", not self.synth.bass_muted),
            ("MUTE_MEL", "Mel OFF" if self.synth.melody_muted else "Mel ON", not self.synth.melody_muted),
        ]
        n = len(specs)
        pad_x, gap = 12, 6
        bw = max(60, (w - pad_x * 2 - gap * (n - 1)) // n)
        self.buttons = []
        for i, (action, lbl, active) in enumerate(specs):
            bx1 = pad_x + i * (bw + gap)
            bx2 = bx1 + bw
            self.buttons.append((action, (bx1, bar_y1, bx2, bar_y2)))
            bg = ACCENT_GREEN_BGR if active else (46, 50, 60)
            fg = (12, 16, 18) if active else TEXT_WHITE_BGR
            cv2.rectangle(out, (bx1, bar_y1), (bx2, bar_y2), bg, -1, cv2.LINE_AA)
            (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            cv2.putText(out, lbl, (bx1 + (bw - lw) // 2, bar_y1 + (bar_y2 - bar_y1 + lh) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, fg, 1, cv2.LINE_AA)

        # Toast banner
        if self.toast_text and now < self.toast_until:
            (tw, _), _ = cv2.getTextSize(self.toast_text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
            tx1, ty1 = (w - tw) // 2 - 20, 96
            self._alpha_rect(out, (tx1, ty1), (tx1 + tw + 40, ty1 + 38), (18, 22, 28), 0.88)
            cv2.rectangle(out, (tx1, ty1), (tx1 + tw + 40, ty1 + 38), ACCENT_CYAN_BGR, 1, cv2.LINE_AA)
            cv2.putText(out, self.toast_text, (tx1 + 20, ty1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ACCENT_CYAN_BGR, 2, cv2.LINE_AA)

        return out


# ---------------------------------------------------------------------------
# Camera Opener & Main Loop
# ---------------------------------------------------------------------------

def open_camera(index: int, width: int, height: int) -> Optional[cv2.VideoCapture]:
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Hand Gesture Music Studio")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--width", type=int, default=960, help="Capture width")
    parser.add_argument("--height", type=int, default=540, help="Capture height")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirror flip")
    args = parser.parse_args()

    if not HAS_MEDIAPIPE:
        print("[ERROR] MediaPipe is not installed.")
        return 1
    if not MODEL_PATH.is_file():
        print(f"[ERROR] Model not found at: {MODEL_PATH}")
        return 1

    synth = SynthAudioEngine()
    audio_ok = synth.start()
    tracker = StudioHandTracker(MODEL_PATH)
    ui = StudioUI(synth, tracker)

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print(f"[ERROR] Could not open webcam index {args.camera}.")
        tracker.close()
        synth.stop()
        return 1

    mirror = not args.no_mirror
    window_name = "Hand Gesture Music Studio"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.width, args.height)
    cv2.setMouseCallback(window_name, ui.handle_mouse)

    prev_time = time.monotonic()
    fps = 30.0

    print("\n=== Hand Gesture Music Studio (Bass + Beat + Auto-Tune Melody) ===")
    print(f"  Audio engine: {'ACTIVE (44.1 kHz live synth)' if audio_ok else 'MUTED (sounddevice unavailable)'}")
    print("  LEFT HAND  : Bass volume/filter/root  | Pinch = Beat ON/OFF")
    print("  RIGHT HAND : Auto-Tune Melody pitch   | Pinch = Auto-Tune ON/OFF")
    print("  Keys: Space Beat | B Style | A AutoTune | T Scale | [/] BPM | 1 Bass | 2 Mel | D Skeleton | Q Quit\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = fps * 0.88 + (1.0 / dt) * 0.12

            hands = tracker.process(frame, synth, now=now)
            if hands.toast:
                ui.show_toast(hands.toast)

            out = ui.draw(frame, hands, fps, now=now)
            cv2.imshow(window_name, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                ui.run_action("TOGGLE_BEAT")
            elif key in (ord("b"), ord("B")):
                ui.run_action("CYCLE_BEAT")
            elif key in (ord("a"), ord("A")):
                ui.run_action("TOGGLE_AUTOTUNE")
            elif key in (ord("t"), ord("T")):
                ui.run_action("CYCLE_SCALE")
            elif key == ord("["):
                ui.run_action("BPM_DOWN")
            elif key == ord("]"):
                ui.run_action("BPM_UP")
            elif key == ord("1"):
                ui.run_action("MUTE_BASS")
            elif key == ord("2"):
                ui.run_action("MUTE_MEL")
            elif key in (ord("d"), ord("D")):
                ui.show_skeleton = not ui.show_skeleton
            elif key in (ord("m"), ord("M")):
                mirror = not mirror
    finally:
        cap.release()
        tracker.close()
        synth.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
