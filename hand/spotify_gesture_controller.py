"""
Spotify Hand Swipe Controller (Separate Page — MediaPipe 21-Point AI)
=====================================================================
Control REAL Spotify playback on Windows using fast, natural hand swipes —
zero synthesized melodies, zero API keys or Spotify Developer setup needed!

Works instantly with Spotify Desktop (and Spotify Web Player / YouTube Music
via Windows Global Media Keys). Reads the live currently playing song title
and artist directly from the Spotify Desktop window.

Hand Controls:
  Swipe RIGHT  ->  Next Track
  Swipe LEFT   <-  Previous Track
  Swipe UP     ^   Volume Up (+6%)
  Swipe DOWN   v   Volume Down (-6%)
  Pinch (Thumb + Index tips touch) -> Play / Pause

Clickable Buttons & Keyboard:
  Space      : Play / Pause
  Right / N  : Next Track
  Left  / P  : Previous Track
  Up   / +   : Volume Up
  Down / -   : Volume Down
  O          : Open / Launch Spotify
  D          : Toggle hand skeleton overlay
  M          : Toggle mirror flip
  Q / Esc    : Quit
"""

from __future__ import annotations

import argparse
from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import time
from typing import Callable, Deque, List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


# ---------------------------------------------------------------------------
# Constants & Palette (Spotify Theme)
# ---------------------------------------------------------------------------

SPOTIFY_GREEN_BGR = (84, 185, 29)     # #1DB954
SPOTIFY_BRIGHT_BGR = (120, 232, 68)
DARK_CARD_BGR = (20, 20, 20)
TEXT_WHITE_BGR = (246, 248, 246)
TEXT_MUTED_BGR = (182, 188, 182)

# Windows Virtual Key codes & flags for reliable media control
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

# Direct Windows WM_APPCOMMAND codes (works even when Spotify is minimized!)
WM_APPCOMMAND = 0x0319
APPCOMMAND_VOLUME_DOWN = 9
APPCOMMAND_VOLUME_UP = 10
APPCOMMAND_MEDIA_NEXTTRACK = 11
APPCOMMAND_MEDIA_PREVIOUSTRACK = 12
APPCOMMAND_MEDIA_PLAY_PAUSE = 14

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
ULONG_PTR = ctypes.c_size_t


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", _KEYBDINPUT),
        ("mi", _MOUSEINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

DETECT_WIDTH = 480
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


# ---------------------------------------------------------------------------
# Windows Spotify Media Controller (Zero API Key Needed!)
# ---------------------------------------------------------------------------

@dataclass
class SpotifyStatus:
    running: bool = False
    playing: bool = False
    track: str = "Open Spotify to play music"
    artist: str = ""


class WindowsSpotifyController:
    """Controls Spotify Desktop directly via WM_APPCOMMAND + global SendInput extended media keys."""

    def __init__(self) -> None:
        self._is_win = sys.platform == "win32"
        self._user32 = ctypes.windll.user32 if self._is_win else None
        self._kernel32 = ctypes.windll.kernel32 if self._is_win else None
        self._last_poll_time: float = 0.0
        self._cached_status = SpotifyStatus()
        self._cached_hwnd: int = 0
        if self._is_win and self._user32 is not None:
            self._user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
            self._user32.SendInput.restype = wintypes.UINT
            self._user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
            self._user32.PostMessageW.restype = wintypes.BOOL
            self._user32.IsWindow.argtypes = (wintypes.HWND,)
            self._user32.IsWindow.restype = wintypes.BOOL
            self._user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
            self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    def _get_process_name(self, hwnd: int) -> str:
        if not self._is_win or self._user32 is None or self._kernel32 is None:
            return ""
        pid = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == 0:
            return ""
        handle = self._kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            if self._kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return Path(buf.value).name.lower()
            return ""
        finally:
            self._kernel32.CloseHandle(handle)

    def _find_spotify_window(self) -> Tuple[int, str]:
        """Return (hwnd, title) strictly for the real Spotify.exe window."""
        if not self._is_win or self._user32 is None:
            return 0, ""

        found: List[Tuple[int, str]] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def enum_cb(hwnd: int, _lparam: int) -> bool:
            if not self._user32.IsWindowVisible(hwnd):
                return True
            length = self._user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            if self._get_process_name(hwnd) == "spotify.exe":
                buf = ctypes.create_unicode_buffer(length + 1)
                self._user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value.strip():
                    found.append((hwnd, buf.value.strip()))
            return True

        try:
            self._user32.EnumWindows(WNDENUMPROC(enum_cb), 0)
        except Exception:
            return 0, ""

        if not found:
            return 0, ""
        # Prefer the window with "Artist - Track" title if multiple exist
        for hwnd, title in found:
            if " - " in title:
                return hwnd, title
        return found[0]

    def _send_extended_media_key(self, vk_code: int, repeat: int = 1) -> bool:
        """Send modern Windows extended media key via SendInput (works for Spotify Web / YouTube / Chrome)."""
        if not self._is_win or self._user32 is None:
            return False
        scan = self._user32.MapVirtualKeyW(vk_code, 0)
        sent_ok = False
        for _ in range(repeat):
            down = _INPUT(type=INPUT_KEYBOARD)
            down.u.ki = _KEYBDINPUT(wVk=vk_code, wScan=scan, dwFlags=KEYEVENTF_EXTENDEDKEY, time=0, dwExtraInfo=0)
            up = _INPUT(type=INPUT_KEYBOARD)
            up.u.ki = _KEYBDINPUT(wVk=vk_code, wScan=scan, dwFlags=KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, time=0, dwExtraInfo=0)
            n1 = self._user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
            time.sleep(0.035)
            n2 = self._user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
            sent_ok = (n1 == 1 and n2 == 1)
            if repeat > 1:
                time.sleep(0.025)
        return sent_ok

    def _send_media_command(self, label: str, vk_code: int, app_cmd: int, repeat: int = 1) -> None:
        if not self._is_win or self._user32 is None:
            return
        # Refresh Spotify HWND if cached handle disappeared
        hwnd = self._cached_hwnd
        if hwnd and not self._user32.IsWindow(hwnd):
            hwnd = 0
        if not hwnd:
            hwnd, _ = self._find_spotify_window()
            self._cached_hwnd = hwnd

        # For NEXT/PREV/PLAY_PAUSE, send WM_APPCOMMAND directly to Spotify.exe if running!
        if hwnd and app_cmd in (APPCOMMAND_MEDIA_NEXTTRACK, APPCOMMAND_MEDIA_PREVIOUSTRACK, APPCOMMAND_MEDIA_PLAY_PAUSE):
            self._user32.PostMessageW(hwnd, WM_APPCOMMAND, hwnd, int(app_cmd << 16))
            print(f"[SPOTIFY] {label} -> sent directly to Spotify.exe (WM_APPCOMMAND)")
            return

        # Otherwise (Spotify Web / YouTube / volume), send proper extended SendInput key!
        ok = self._send_extended_media_key(vk_code, repeat=repeat)
        print(f"[MEDIA KEY] {label} -> SendInput extended key (ok={ok})")

    def next_track(self) -> str:
        self._send_media_command("NEXT", VK_MEDIA_NEXT_TRACK, APPCOMMAND_MEDIA_NEXTTRACK)
        return "NEXT TRACK  >>"

    def prev_track(self) -> str:
        self._send_media_command("PREV", VK_MEDIA_PREV_TRACK, APPCOMMAND_MEDIA_PREVIOUSTRACK)
        return "<<  PREV TRACK"

    def play_pause(self) -> str:
        self._send_media_command("PLAY/PAUSE", VK_MEDIA_PLAY_PAUSE, APPCOMMAND_MEDIA_PLAY_PAUSE)
        return "PLAY / PAUSE"

    def volume_up(self, steps: int = 3) -> str:
        self._send_media_command("VOL+", VK_VOLUME_UP, APPCOMMAND_VOLUME_UP, repeat=steps)
        return "VOLUME UP  +"

    def volume_down(self, steps: int = 3) -> str:
        self._send_media_command("VOL-", VK_VOLUME_DOWN, APPCOMMAND_VOLUME_DOWN, repeat=steps)
        return "VOLUME DOWN  -"

    def open_spotify(self) -> str:
        if self._is_win:
            try:
                os.startfile("spotify:")
                return "LAUNCHING SPOTIFY..."
            except OSError:
                return "Spotify app not found"
        return "Windows only"

    @staticmethod
    def parse_window_title(title: str) -> SpotifyStatus:
        clean = title.strip()
        if not clean:
            return SpotifyStatus()
        lower = clean.lower()
        if lower in ("spotify", "spotify free", "spotify premium"):
            return SpotifyStatus(running=True, playing=False, track="Paused / Ready", artist="Spotify Desktop")
        if " - " in clean:
            artist, track = clean.split(" - ", 1)
            return SpotifyStatus(running=True, playing=True, track=track.strip(), artist=artist.strip())
        return SpotifyStatus(running=True, playing=False, track=clean, artist="Spotify")

    def get_status(self, now: Optional[float] = None) -> SpotifyStatus:
        if not self._is_win or self._user32 is None:
            return self._cached_status
        if now is None:
            now = time.monotonic()
        if now - self._last_poll_time < 0.65:
            return self._cached_status
        self._last_poll_time = now

        hwnd, title = self._find_spotify_window()
        self._cached_hwnd = hwnd
        if hwnd and title:
            self._cached_status = self.parse_window_title(title)
        else:
            self._cached_status = SpotifyStatus(
                running=False, playing=False, track="Global Media Keys Active", artist="Open Spotify Desktop or Web"
            )
        return self._cached_status


# ---------------------------------------------------------------------------
# Hand Swipe & Pinch Detector (MediaPipe 21-Point AI)
# ---------------------------------------------------------------------------

@dataclass
class SwipeState:
    hands_found: int = 0
    palm_xy: Optional[Tuple[int, int]] = None
    hand_points: List[np.ndarray] = field(default_factory=list)
    trail_points: List[Tuple[int, int]] = field(default_factory=list)
    action: Optional[str] = None  # NEXT, PREV, VOL_UP, VOL_DOWN, PLAY_PAUSE
    armed: bool = True            # True when ready for next swipe (shows WAIT during rebound)


class HandSwipeDetector:
    """Detects fast Left/Right/Up/Down palm swipes + Thumb+Index play/pause pinch."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.landmarker = None
        if model_path.is_file() and HAS_MEDIAPIPE:
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,  # Single-hand tracking is faster & cleaner for swipes!
                min_hand_detection_confidence=0.48,
                min_hand_presence_confidence=0.48,
                min_tracking_confidence=0.48,
            )
            self.landmarker = mp_vision.HandLandmarker.create_from_options(options)

        self._last_ts_ms: int = 0
        self.history: Deque[Tuple[float, float, float]] = deque(maxlen=24)  # (t, norm_x, norm_y)
        self.trail_px: Deque[Tuple[float, int, int]] = deque(maxlen=20)     # (t, px_x, px_y)

        # Swipe tuning (strict intentional flick + consistent direction + re-arm)
        self.window_seconds: float = 0.24
        self.min_dx: float = 0.23
        self.min_dy: float = 0.19
        self.min_vx: float = 0.85
        self.min_vy: float = 0.72
        self.axis_ratio: float = 1.65
        self.consistency_ratio: float = 0.70

        self.last_action_time: float = 0.0
        self.track_cooldown: float = 1.20
        self.vol_cooldown: float = 0.45
        self.pinch_cooldown: float = 0.85
        self.last_pinch_state: bool = False

        # Re-arm state: after NEXT/PREV, ignore return-hand motion until hand slows/pauses
        self.armed: bool = True
        self.still_since: Optional[float] = None
        self.rearm_still_seconds: float = 0.18
        self.rearm_speed_thresh: float = 0.35

    def close(self) -> None:
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass

    def _next_timestamp_ms(self, now: float) -> int:
        ts = int(now * 1000.0)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def _step_consistency(self, values: List[float], direction: int) -> float:
        """Fraction of step-to-step deltas matching the intended swipe sign (+1/-1)."""
        if len(values) < 2:
            return 1.0
        total = 0
        matched = 0
        for i in range(1, len(values)):
            step = values[i] - values[i - 1]
            if abs(step) < 0.003:
                continue
            total += 1
            if (step > 0 and direction > 0) or (step < 0 and direction < 0):
                matched += 1
        return (matched / float(total)) if total > 0 else 0.0

    def evaluate_landmarks(
        self,
        norm_pts: np.ndarray,
        frame_w: int,
        frame_h: int,
        now: float,
    ) -> SwipeState:
        """Core pure-math gesture engine with rebound suppression & re-arm."""
        state = SwipeState(hands_found=1, armed=self.armed)
        px_pts = np.stack([norm_pts[:, 0] * frame_w, norm_pts[:, 1] * frame_h], axis=1)
        state.hand_points = [np.round(px_pts).astype(np.int32)]

        # Use middle MCP (landmark 9) — rock-solid palm center even when fingers curl
        nx, ny = float(norm_pts[9, 0]), float(norm_pts[9, 1])
        px, py = int(nx * frame_w), int(ny * frame_h)
        state.palm_xy = (px, py)

        prev_sample = self.history[-1] if self.history else None
        inst_speed = 0.0
        if prev_sample is not None:
            pdt = max(1e-3, now - prev_sample[0])
            inst_speed = float(np.hypot(nx - prev_sample[1], ny - prev_sample[2]) / pdt)

        self.history.append((now, nx, ny))
        self.trail_px.append((now, px, py))
        while self.history and (now - self.history[0][0]) > self.window_seconds:
            self.history.popleft()
        while self.trail_px and (now - self.trail_px[0][0]) > 0.38:
            self.trail_px.popleft()
        state.trail_points = [(x, y) for _, x, y in self.trail_px]

        # Re-arm logic after NEXT / PREV: wait for cooldown AND hand pause/slowdown
        elapsed = (now - self.last_action_time) if self.last_action_time > 0.0 else 999.0
        if not self.armed:
            if inst_speed < self.rearm_speed_thresh:
                if self.still_since is None:
                    self.still_since = now
                elif (now - self.still_since) >= self.rearm_still_seconds and elapsed >= self.track_cooldown:
                    self.armed = True
                    self.still_since = None
                    self.history.clear()
                    self.history.append((now, nx, ny))
            else:
                self.still_since = None
        state.armed = self.armed

        # 1) Pinch gesture: Thumb Tip (4) + Index Tip (8) -> Play / Pause (only when not whipping hand!)
        palm_size = float(np.linalg.norm(norm_pts[9] - norm_pts[0]))
        pinch_dist = float(np.linalg.norm(norm_pts[4] - norm_pts[8]))
        is_pinching = palm_size > 0.04 and pinch_dist < palm_size * 0.27 and inst_speed < 0.85

        if is_pinching and not self.last_pinch_state:
            if elapsed >= self.pinch_cooldown:
                self.last_pinch_state = True
                self.last_action_time = now
                self.history.clear()
                state.action = "PLAY_PAUSE"
                return state
        self.last_pinch_state = is_pinching

        # 2) Directional Swipe Detection (RIGHT/LEFT = track, UP/DOWN = volume)
        if len(self.history) >= 3:
            t0, x0, y0 = self.history[0]
            dt = now - t0
            if dt >= 0.07:
                dx = nx - x0
                dy = ny - y0
                adx, ady = abs(dx), abs(dy)
                vx, vy = adx / dt, ady / dt
                xs = [s[1] for s in self.history]
                ys = [s[2] for s in self.history]

                # Track change requires ARMED state (kills return-hand reverse swipe!)
                if (
                    self.armed
                    and adx >= self.min_dx
                    and adx >= ady * self.axis_ratio
                    and vx >= self.min_vx
                ):
                    direction = 1 if dx > 0 else -1
                    if self._step_consistency(xs, direction) >= self.consistency_ratio:
                        self.last_action_time = now
                        self.armed = False
                        self.still_since = None
                        self.history.clear()
                        state.armed = False
                        state.action = "NEXT" if direction > 0 else "PREV"
                        return state

                if ady >= self.min_dy and ady >= adx * self.axis_ratio and vy >= self.min_vy:
                    direction = 1 if dy > 0 else -1
                    if elapsed >= self.vol_cooldown and self._step_consistency(ys, direction) >= self.consistency_ratio:
                        self.last_action_time = now
                        self.history.clear()
                        state.action = "VOL_UP" if dy < 0 else "VOL_DOWN"
                        return state

        return state

    def process(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> SwipeState:
        if now is None:
            now = time.monotonic()
        if self.landmarker is None:
            return SwipeState()

        fh, fw = frame_bgr.shape[:2]
        if fw > DETECT_WIDTH:
            dh = max(1, int(fh * (DETECT_WIDTH / float(fw))))
            small = cv2.resize(frame_bgr, (DETECT_WIDTH, dh), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        detection = self.landmarker.detect_for_video(mp_img, self._next_timestamp_ms(now))
        if not detection.hand_landmarks:
            self.last_pinch_state = False
            # Hand left frame -> immediately re-arm for the next swipe!
            if not self.armed and (now - self.last_action_time) >= 0.45:
                self.armed = True
                self.still_since = None
                self.history.clear()
            while self.history and (now - self.history[0][0]) > self.window_seconds:
                self.history.popleft()
            while self.trail_px and (now - self.trail_px[0][0]) > 0.35:
                self.trail_px.popleft()
            return SwipeState(trail_points=[(x, y) for _, x, y in self.trail_px], armed=self.armed)

        lm_list = detection.hand_landmarks[0]
        norm_pts = np.array([[lm.x, lm.y] for lm in lm_list], dtype=np.float32)
        return self.evaluate_landmarks(norm_pts, fw, fh, now)


# ---------------------------------------------------------------------------
# Spotify-Themed UI & Clickable Control Bar
# ---------------------------------------------------------------------------

class SpotifyUI:
    def __init__(self, controller: WindowsSpotifyController) -> None:
        self.controller = controller
        self.buttons: List[Tuple[str, Tuple[int, int, int, int]]] = []
        self.banner_text: str = ""
        self.banner_kind: str = ""
        self.banner_until: float = 0.0
        self.show_skeleton: bool = True
        self.on_action: Optional[Callable[[str], None]] = None

    def trigger_feedback(self, kind: str, text: str, duration: float = 1.05) -> None:
        self.banner_kind = kind
        self.banner_text = text
        self.banner_until = time.monotonic() + duration

    @staticmethod
    def _alpha_rect(
        img: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        alpha: float,
    ) -> None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = max(0, pt1[0]), max(0, pt1[1]), min(w, pt2[0]), min(h, pt2[1])
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        cv2.addWeighted(np.full_like(roi, color), alpha, roi, 1.0 - alpha, 0, roi)

    def handle_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for name, (bx1, by1, bx2, by2) in self.buttons:
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                if self.on_action is not None:
                    self.on_action(name)
                return

    @staticmethod
    def _draw_swipe_trail(img: np.ndarray, trail: List[Tuple[int, int]]) -> None:
        n = len(trail)
        if n < 2:
            return
        for i in range(1, n):
            t = i / float(n)
            thick = max(2, int(2 + 12 * t))
            col = (
                int(SPOTIFY_GREEN_BGR[0] * (0.35 + 0.65 * t)),
                int(SPOTIFY_GREEN_BGR[1] * (0.35 + 0.65 * t)),
                int(SPOTIFY_GREEN_BGR[2] * (0.35 + 0.65 * t)),
            )
            cv2.line(img, trail[i - 1], trail[i], col, thick, cv2.LINE_AA)
        cv2.circle(img, trail[-1], 9, SPOTIFY_BRIGHT_BGR, -1, cv2.LINE_AA)
        cv2.circle(img, trail[-1], 14, SPOTIFY_GREEN_BGR, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_skeleton(img: np.ndarray, hand_pts_list: List[np.ndarray]) -> None:
        for pts in hand_pts_list:
            for a, b in HAND_CONNECTIONS:
                cv2.line(
                    img,
                    tuple(int(v) for v in pts[a]),
                    tuple(int(v) for v in pts[b]),
                    (175, 225, 190),
                    1,
                    cv2.LINE_AA,
                )
            for idx in (4, 8, 9):
                col = SPOTIFY_BRIGHT_BGR if idx == 9 else (255, 255, 255)
                cv2.circle(img, tuple(int(v) for v in pts[idx]), 5, col, -1, cv2.LINE_AA)

    def _draw_action_overlay(self, img: np.ndarray, now: float) -> None:
        if not self.banner_text or now >= self.banner_until:
            return
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2 - 12
        # Translucent centered Spotify action pill
        (tw, th), _ = cv2.getTextSize(self.banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.92, 2)
        pw = tw + 68
        ph = 70
        x1, y1 = cx - pw // 2, cy - ph // 2
        self._alpha_rect(img, (x1, y1), (x1 + pw, y1 + ph), (16, 18, 16), 0.84)
        cv2.rectangle(img, (x1, y1), (x1 + pw, y1 + ph), SPOTIFY_GREEN_BGR, 2, cv2.LINE_AA)
        cv2.putText(
            img,
            self.banner_text,
            (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.92,
            SPOTIFY_BRIGHT_BGR,
            2,
            cv2.LINE_AA,
        )

    def draw(
        self,
        frame: np.ndarray,
        swipe: SwipeState,
        status: SpotifyStatus,
        fps: float,
        now: Optional[float] = None,
    ) -> np.ndarray:
        if now is None:
            now = time.monotonic()

        out = frame.copy()
        h, w = out.shape[:2]

        # Subtle dark cinema vignette tint so Spotify green pops cleanly
        if self.show_skeleton and swipe.hand_points:
            self._draw_skeleton(out, swipe.hand_points)
        if swipe.trail_points:
            self._draw_swipe_trail(out, swipe.trail_points)

        # --- Top-left Spotify Now Playing Card ---
        card_w = min(450, w - 210)
        self._alpha_rect(out, (14, 12), (14 + card_w, 82), DARK_CARD_BGR, 0.82)
        cv2.rectangle(out, (14, 12), (14 + card_w, 82), SPOTIFY_GREEN_BGR, 1, cv2.LINE_AA)
        # Green Spotify badge dot
        dot_color = SPOTIFY_GREEN_BGR if status.running else (95, 105, 95)
        cv2.circle(out, (38, 47), 12, dot_color, -1, cv2.LINE_AA)
        # Mini waveform bars inside circle
        for dx, bh in ((-4, 4), (0, 8), (4, 5)):
            cv2.line(out, (38 + dx, 47 + bh // 2), (38 + dx, 47 - bh // 2), (12, 18, 12), 2, cv2.LINE_AA)

        track_disp = status.track[:36] + ("..." if len(status.track) > 36 else "")
        artist_disp = (status.artist or "Spotify Control Ready")[:42]
        cv2.putText(out, "SPOTIFY GESTURE CONTROL", (60, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, SPOTIFY_BRIGHT_BGR, 1, cv2.LINE_AA)
        cv2.putText(out, track_disp, (60, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT_WHITE_BGR, 1, cv2.LINE_AA)
        cv2.putText(out, artist_disp, (60, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED_BGR, 1, cv2.LINE_AA)

        # --- Top-right Hand & FPS Pill ---
        if swipe.hands_found:
            if swipe.armed:
                h_label, h_color = "SWIPE READY", SPOTIFY_BRIGHT_BGR
            else:
                h_label, h_color = "WAIT (RESET)", (90, 200, 255)
        else:
            h_label, h_color = "SHOW HAND", TEXT_MUTED_BGR
        right_text = f"{h_label}  |  {fps:4.1f} FPS"
        (rw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        self._alpha_rect(out, (w - rw - 32, 12), (w - 14, 42), DARK_CARD_BGR, 0.80)
        cv2.putText(out, right_text, (w - rw - 23, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.44, h_color, 1, cv2.LINE_AA)

        # Subtle gesture cheat-sheet on right side edge
        guide = [
            "Swipe RIGHT -> Next",
            "Swipe LEFT  <- Prev",
            "Swipe UP    ^  Vol +",
            "Swipe DOWN  v  Vol -",
            "Pinch       || Play/Pause",
        ]
        gy = 64
        self._alpha_rect(out, (w - 196, 50), (w - 14, 150), DARK_CARD_BGR, 0.62)
        for line in guide:
            cv2.putText(out, line, (w - 186, gy), cv2.FONT_HERSHEY_SIMPLEX, 0.37, TEXT_WHITE_BGR, 1, cv2.LINE_AA)
            gy += 18

        # Action banner in center on swipe/pinch
        self._draw_action_overlay(out, now)

        # --- Bottom clickable Spotify control bar ---
        bar_h = 54
        y_top = h - bar_h
        self._alpha_rect(out, (0, y_top), (w, h), (16, 18, 16), 0.86)

        specs = [
            ("PREV", "<< Prev"),
            ("PLAY_PAUSE", "Play / Pause"),
            ("NEXT", "Next >>"),
            ("VOL_DOWN", "Vol -"),
            ("VOL_UP", "Vol +"),
            ("OPEN_SPOTIFY", "Open Spotify"),
        ]
        n = len(specs)
        pad_x, gap = 14, 10
        btn_w = max(72, (w - pad_x * 2 - gap * (n - 1)) // n)
        self.buttons = []
        for idx, (action_name, label) in enumerate(specs):
            bx1 = pad_x + idx * (btn_w + gap)
            by1, bx2, by2 = y_top + 9, bx1 + btn_w, h - 9
            self.buttons.append((action_name, (bx1, by1, bx2, by2)))

            is_primary = action_name in ("PLAY_PAUSE", "OPEN_SPOTIFY")
            bg = SPOTIFY_GREEN_BGR if is_primary else (42, 46, 42)
            fg = (12, 16, 12) if is_primary else TEXT_WHITE_BGR
            cv2.rectangle(out, (bx1, by1), (bx2, by2), bg, -1, cv2.LINE_AA)
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(out, label, (bx1 + (btn_w - lw) // 2, by1 + (by2 - by1 + lh) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fg, 1, cv2.LINE_AA)

        return out


# ---------------------------------------------------------------------------
# Camera Opener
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


# ---------------------------------------------------------------------------
# Main Interactive Loop
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Spotify Hand Swipe Controller")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--width", type=int, default=960, help="Capture width")
    parser.add_argument("--height", type=int, default=540, help="Capture height")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror")
    parser.add_argument("--open-spotify", action="store_true", help="Launch Spotify automatically at startup")
    args = parser.parse_args()

    if not HAS_MEDIAPIPE:
        print("[ERROR] MediaPipe is not installed. Run: pip install --no-deps mediapipe")
        return 1
    if not MODEL_PATH.is_file():
        print(f"[ERROR] Model not found at: {MODEL_PATH}")
        return 1

    detector = HandSwipeDetector(MODEL_PATH)
    controller = WindowsSpotifyController()
    ui = SpotifyUI(controller)

    def execute_action(action: str) -> None:
        if action == "NEXT":
            ui.trigger_feedback(action, controller.next_track())
        elif action == "PREV":
            ui.trigger_feedback(action, controller.prev_track())
        elif action == "VOL_UP":
            ui.trigger_feedback(action, controller.volume_up(), duration=0.75)
        elif action == "VOL_DOWN":
            ui.trigger_feedback(action, controller.volume_down(), duration=0.75)
        elif action == "PLAY_PAUSE":
            ui.trigger_feedback(action, controller.play_pause())
        elif action == "OPEN_SPOTIFY":
            ui.trigger_feedback(action, controller.open_spotify(), duration=1.5)

    ui.on_action = execute_action

    if args.open_spotify:
        execute_action("OPEN_SPOTIFY")

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print(f"[ERROR] Could not open webcam index {args.camera}. Try --camera 1.")
        detector.close()
        return 1

    mirror = not args.no_mirror
    window_name = "Spotify Hand Swipe Controller"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.width, args.height)
    cv2.setMouseCallback(window_name, ui.handle_mouse)

    prev_time = time.monotonic()
    fps = 30.0

    print("\n=== Spotify Hand Swipe Controller ===")
    print("  Swipe RIGHT -> Next Track   |  Swipe LEFT <- Previous Track")
    print("  Swipe UP    ^  Volume Up    |  Swipe DOWN v  Volume Down")
    print("  Pinch (Thumb + Index)       -> Play / Pause")
    print("  Keys: Space Play/Pause | N/P Next/Prev | +/- Vol | O Open Spotify | D Skeleton | Q Quit\n")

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

            swipe = detector.process(frame, now=now)
            if swipe.action is not None:
                execute_action(swipe.action)

            status = controller.get_status(now=now)
            out = ui.draw(frame, swipe, status, fps, now=now)
            cv2.imshow(window_name, out)

            key_ex = cv2.waitKeyEx(1)
            key = key_ex & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                execute_action("PLAY_PAUSE")
            elif key in (ord("n"), ord("N")) or key_ex == 2555904:  # N or Windows Right arrow
                execute_action("NEXT")
            elif key in (ord("p"), ord("P")) or key_ex == 2424832:  # P or Windows Left arrow
                execute_action("PREV")
            elif key in (ord("+"), ord("=")) or key_ex == 2490368:  # + or Windows Up arrow
                execute_action("VOL_UP")
            elif key in (ord("-"), ord("_")) or key_ex == 2621440:  # - or Windows Down arrow
                execute_action("VOL_DOWN")
            elif key in (ord("o"), ord("O")):
                execute_action("OPEN_SPOTIFY")
            elif key in (ord("d"), ord("D")):
                ui.show_skeleton = not ui.show_skeleton
            elif key in (ord("m"), ord("M")):
                mirror = not mirror
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
