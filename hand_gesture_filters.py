"""
Hand Gesture Multi-Filter Portal (MediaPipe 21-Point AI + OpenCV)
=================================================================
Real-time webcam app powered by Google's official MediaPipe Hand Landmarker
(21 exact 3D landmarks per hand — immune to brown curtains, walls, wood & faces!).

Startup Mode: FINGER BORDER
  Raise BOTH hands so the AI locks onto all 4 fingertips:
    Left Hand  Index Tip (8) + Thumb Tip (4)  -> Left edge corners (TL, BL)
    Right Hand Index Tip (8) + Thumb Tip (4)  -> Right edge corners (TR, BR)

Built-in Hand Gestures (works smoothly on either hand!):
  Touch Thumb (4) + Pinky (20)  : Switch to NEXT filter (1 -> 2 -> ... -> 9)
  Touch Thumb (4) + Middle (12) : Clear trail canvas (Pastel Echo / Neon Ghost)

Mouse & Keyboard Controls:
  Click bottom filter pills : Jump directly to a filter
  Drag box interior/corners : Switch to Mouse Drag Box mode & resize
  1-9    : Select filter directly
  N / P  : Next / Previous filter
  E      : Toggle Finger Border / Mouse Drag Box mode
  C      : Clear trail canvas
  L      : Toggle Trail Layer (Behind You / Over Live)
  F      : Toggle Trail Mode (Persist / Fade)
  D      : Toggle subtle hand skeleton overlay
  B      : Recalibrate background (for Pastel Echo / Neon trails)
  H      : Toggle HUD overlays
  M      : Toggle mirror flip
  S      : Save screenshot to ./captures/
  R      : Reset portal box & smoother
  Q / Esc: Quit
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import math
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Optional import check so headless syntax checks stay clear and informative
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


# ---------------------------------------------------------------------------
# Filter & Palette Definitions
# ---------------------------------------------------------------------------

FILTERS: List[Tuple[str, str]] = [
    ("Pastel Echo", "Pastel"),
    ("Mono B&W", "Mono"),
    ("Neon Ghost", "Neon"),
    ("Cartoon Cel", "Cartoon"),
    ("Thermal Vision", "Thermal"),
    ("Cyber Wireframe", "Cyber"),
    ("Pixel 8-Bit", "Pixel"),
    ("Pencil Sketch", "Sketch"),
    ("Glitch Mirror", "Glitch"),
]

TRAIL_FILTER_IDS = {0, 2}

PASTEL_PALETTE_BGR: List[Tuple[int, int, int]] = [
    (232, 226, 66),   # Bright Aqua / Cyan
    (218, 228, 92),   # Soft Turquoise
    (176, 232, 118),  # Mint Seafoam
    (128, 212, 92),   # Jade Green
    (178, 198, 70),   # Teal Green
    (238, 184, 72),   # Sky Blue
    (232, 146, 108),  # Periwinkle
    (222, 134, 214),  # Soft Orchid
    (194, 130, 244),  # Bubblegum Pink
    (158, 162, 250),  # Pastel Coral / Salmon
    (142, 194, 248),  # Soft Peach
    (196, 218, 126),  # Cool Mint
]

NEON_PALETTE_BGR: List[Tuple[int, int, int]] = [
    (255, 235, 30),   # Electric Cyan
    (255, 90, 210),   # Hot Magenta
    (90, 255, 110),   # Neon Lime
    (40, 190, 255),   # Cyber Amber
    (255, 120, 90),   # Electric Blue
    (180, 70, 255),   # Neon Pink
]

OUTLINE_COLOR_BGR = (28, 36, 42)
PORTAL_GREEN_BGR = (64, 218, 78)
FINGER_BORDER_WHITE_BGR = (248, 252, 255)
FINGER_BORDER_HALO_BGR = (195, 215, 220)

# MediaPipe 21-landmark connections for optional subtle skeleton overlay
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),  # pinky + palm
]

DETECT_WIDTH = 480  # Crisp & fast input width for MediaPipe VIDEO mode (~12-18ms CPU)
SEG_WIDTH = 320     # Fast compact width for optional MOG2 foreground segmentation

MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


def lerp_palette(palette: List[Tuple[int, int, int]], t: float) -> Tuple[int, int, int]:
    n = len(palette)
    pos = (t % 1.0) * n
    i0 = int(pos) % n
    i1 = (i0 + 1) % n
    frac = pos - math.floor(pos)
    c0, c1 = palette[i0], palette[i1]
    return (
        int(c0[0] + (c1[0] - c0[0]) * frac),
        int(c0[1] + (c1[1] - c0[1]) * frac),
        int(c0[2] + (c1[2] - c0[2]) * frac),
    )


def brighten_bgr(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return (
        int(max(0, min(255, color[0] * factor))),
        int(max(0, min(255, color[1] * factor))),
        int(max(0, min(255, color[2] * factor))),
    )


# ---------------------------------------------------------------------------
# MediaPipe 21-Point Hand Tracker (Zero Curtain / Wall / Face Glitches!)
# ---------------------------------------------------------------------------

@dataclass
class HandTrackingResult:
    hands_found: int = 0
    quad: Optional[np.ndarray] = None        # (4, 2) int32 ordered [TL, TR, BR, BL]
    quad_active: bool = False
    hand_points: List[np.ndarray] = field(default_factory=list)  # list of (21, 2) int32
    triggered_action: Optional[str] = None   # "NEXT_FILTER" or "CLEAR"


class MediaPipeHandTracker:
    """Accurate 2-hand fingertip tracking & pinch gestures using MediaPipe Tasks."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not HAS_MEDIAPIPE:
            raise RuntimeError(
                "MediaPipe is not installed. Run: pip install --no-deps mediapipe"
            )
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand model not found at: {model_path}\n"
                "Download it from: https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            )

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms: int = 0

        # Smooth corner state (deadzone + adaptive low-pass)
        self.smoothed_quad: Optional[np.ndarray] = None
        self.last_quad_time: float = 0.0
        self.quad_hold_seconds: float = 0.40

        # Pinch gesture cooldowns
        self.last_filter_pinch: float = 0.0
        self.last_clear_pinch: float = 0.0
        self.pinch_cooldown: float = 0.90

    def reset_border(self) -> None:
        self.smoothed_quad = None
        self.last_quad_time = 0.0

    def close(self) -> None:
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

    def _smooth_quad(self, raw_quad: np.ndarray, full_w: int, now: float) -> np.ndarray:
        if self.smoothed_quad is None:
            self.smoothed_quad = raw_quad.copy()
            self.last_quad_time = now
            return np.round(self.smoothed_quad).astype(np.int32)

        deltas = raw_quad - self.smoothed_quad
        dists = np.linalg.norm(deltas, axis=1)
        for i in range(4):
            d = float(dists[i])
            if d < 2.5:
                continue  # Tiny deadzone keeps white frame rock solid when held steady
            # Responsive yet smooth — follows fast hands effortlessly!
            alpha = min(0.72, max(0.32, d / (full_w * 0.09)))
            self.smoothed_quad[i] += deltas[i] * alpha

        self.last_quad_time = now
        return np.round(self.smoothed_quad).astype(np.int32)

    @staticmethod
    def _build_hand_quad(left_pts: np.ndarray, right_pts: np.ndarray) -> np.ndarray:
        """
        Build a non-twisted 4-corner quad [TL, TR, BR, BL] from two hands'
        THUMB_TIP (4) and INDEX_FINGER_TIP (8).
        """
        l_t, l_i = left_pts[4], left_pts[8]
        r_t, r_i = right_pts[4], right_pts[8]

        # Vertical ordering on each hand guarantees zero bowtie twists
        tl, bl = (l_i, l_t) if l_i[1] <= l_t[1] else (l_t, l_i)
        tr, br = (r_i, r_t) if r_i[1] <= r_t[1] else (r_t, r_i)
        return np.array([tl, tr, br, bl], dtype=np.float32)

    def _check_pinch_gestures(
        self, hand_pts_list: List[np.ndarray], now: float
    ) -> Optional[str]:
        for pts in hand_pts_list:
            # Hand scale reference: wrist (0) to middle MCP (9)
            palm_size = float(np.linalg.norm(pts[9] - pts[0]))
            if palm_size < 18.0:
                continue
            thumb = pts[4]
            pinky = pts[20]
            middle = pts[12]

            # Thumb + Pinky touch -> Next Filter (same gesture as RETROLENS!)
            if float(np.linalg.norm(thumb - pinky)) < palm_size * 0.34:
                if now - self.last_filter_pinch >= self.pinch_cooldown:
                    self.last_filter_pinch = now
                    return "NEXT_FILTER"

            # Thumb + Middle touch -> Clear trails
            if float(np.linalg.norm(thumb - middle)) < palm_size * 0.30:
                if now - self.last_clear_pinch >= self.pinch_cooldown:
                    self.last_clear_pinch = now
                    return "CLEAR"
        return None

    def process(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> HandTrackingResult:
        if now is None:
            now = time.monotonic()

        res = HandTrackingResult()
        fh, fw = frame_bgr.shape[:2]

        # Fast compact RGB conversion for MediaPipe VIDEO mode
        if fw > DETECT_WIDTH:
            dh = max(1, int(fh * (DETECT_WIDTH / float(fw))))
            small_bgr = cv2.resize(frame_bgr, (DETECT_WIDTH, dh), interpolation=cv2.INTER_LINEAR)
        else:
            small_bgr = frame_bgr
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        detection = self.landmarker.detect_for_video(mp_img, self._next_timestamp_ms(now))
        landmarks_list = detection.hand_landmarks or []
        res.hands_found = len(landmarks_list)

        for hand_lm in landmarks_list:
            pts = np.array(
                [[lm.x * fw, lm.y * fh] for lm in hand_lm], dtype=np.float32
            )
            res.hand_points.append(pts)

        # Check pinch gestures (Thumb+Pinky = Next Filter, Thumb+Middle = Clear)
        if res.hand_points:
            res.triggered_action = self._check_pinch_gestures(res.hand_points, now)

        # Two-hand fingertip border polygon
        if len(res.hand_points) >= 2:
            # Sort left-to-right by wrist/middle-MCP X coordinate
            ordered = sorted(res.hand_points[:2], key=lambda p: float(p[9][0]))
            raw_quad = self._build_hand_quad(ordered[0], ordered[1])
            raw_quad[:, 0] = np.clip(raw_quad[:, 0], 4, fw - 5)
            raw_quad[:, 1] = np.clip(raw_quad[:, 1], 4, fh - 48)
            res.quad = self._smooth_quad(raw_quad, fw, now)
            res.quad_active = True
        elif self.smoothed_quad is not None and (now - self.last_quad_time) <= self.quad_hold_seconds:
            res.quad = np.round(self.smoothed_quad).astype(np.int32)
            res.quad_active = True
        elif self.smoothed_quad is not None:
            self.smoothed_quad = None

        # Convert float points to int32 for rendering
        res.hand_points = [np.round(p).astype(np.int32) for p in res.hand_points]
        return res


# ---------------------------------------------------------------------------
# Clean Multi-Filter & Pastel Echo Portal Engine
# ---------------------------------------------------------------------------

class PortalFilterEngine:
    """Applies 9 crisp real-time filters inside the 4-fingertip polygon or box."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.seg_w = SEG_WIDTH
        self.seg_h = max(1, int(height * (SEG_WIDTH / float(max(1, width)))))

        self.filter_idx: int = 0
        self.border_mode: str = "fingers"
        self.trail_layer_behind: bool = True
        self.fade_mode: bool = False
        self.show_hud: bool = True
        self.show_skeleton: bool = False
        self.mirror: bool = True

        self.portal_box: List[int] = self.default_portal_box(width, height)

        # Clean low-noise background subtractor (runs ONLY on trail filters!)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=350, varThreshold=42, detectShadows=False
        )
        self.frame_count: int = 0
        self.warmup_frames: int = 12

        # Trail buffers
        self.pastel_canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.pastel_alpha = np.zeros((height, width), dtype=np.uint8)
        self.pastel_fade_f = np.zeros((height, width), dtype=np.float32)
        self.neon_canvas = np.zeros((height, width, 3), dtype=np.uint8)

        self.prev_small_gray: Optional[np.ndarray] = None
        self.stamp_queue: deque[Tuple[List[np.ndarray], Tuple[int, int, int]]] = deque()
        self.stamp_delay: int = 2
        self.color_phase: float = 0.0
        self.last_stamp_centroid: Optional[Tuple[int, int]] = None
        self.last_stamp_frame: int = -999

        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))

    @staticmethod
    def default_portal_box(width: int, height: int) -> List[int]:
        return [int(width * 0.22), int(height * 0.14), int(width * 0.88), int(height * 0.84)]

    def reset_portal_box(self) -> None:
        self.portal_box = self.default_portal_box(self.width, self.height)

    def clear_trails(self) -> None:
        self.pastel_canvas.fill(0)
        self.pastel_alpha.fill(0)
        self.pastel_fade_f.fill(0.0)
        self.neon_canvas.fill(0)
        self.stamp_queue.clear()
        self.last_stamp_centroid = None

    def reset_background(self) -> None:
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=350, varThreshold=42, detectShadows=False
        )
        self.frame_count = 0
        self.prev_small_gray = None

    def ensure_size(self, width: int, height: int) -> None:
        if width == self.width and height == self.height:
            return
        sx = width / float(max(1, self.width))
        sy = height / float(max(1, self.height))
        self.width = width
        self.height = height
        self.seg_w = SEG_WIDTH
        self.seg_h = max(1, int(height * (SEG_WIDTH / float(max(1, width)))))
        self.portal_box = [
            int(self.portal_box[0] * sx),
            int(self.portal_box[1] * sy),
            int(self.portal_box[2] * sx),
            int(self.portal_box[3] * sy),
        ]
        self.clamp_portal_box()
        self.pastel_canvas = cv2.resize(self.pastel_canvas, (width, height))
        self.pastel_alpha = cv2.resize(self.pastel_alpha, (width, height), interpolation=cv2.INTER_NEAREST)
        self.pastel_fade_f = cv2.resize(self.pastel_fade_f, (width, height))
        self.neon_canvas = cv2.resize(self.neon_canvas, (width, height))
        self.prev_small_gray = None

    def clamp_portal_box(self) -> None:
        min_w, min_h = 140, 110
        x1, y1, x2, y2 = self.portal_box
        x1 = max(8, min(self.width - min_w - 8, x1))
        y1 = max(8, min(self.height - min_h - 62, y1))
        x2 = max(x1 + min_w, min(self.width - 8, x2))
        y2 = max(y1 + min_h, min(self.height - 54, y2))
        self.portal_box = [int(x1), int(y1), int(x2), int(y2)]

    # ---- Clean Silhouette Helpers for Pastel Echo & Neon Ghost ---------------

    def _build_hand_silhouette_contours(self, hand_pts_list: List[np.ndarray]) -> List[np.ndarray]:
        """Build clean, zero-noise hand silhouettes directly from MediaPipe 21 landmarks."""
        cnts: List[np.ndarray] = []
        for pts in hand_pts_list:
            hull = cv2.convexHull(pts.astype(np.int32))
            # Inflate softly using a local tight mask + thick finger strokes
            bx, by, bw, bh = cv2.boundingRect(pts)
            pad = max(14, int(max(bw, bh) * 0.16))
            x1, y1 = max(0, bx - pad), max(0, by - pad)
            x2, y2 = min(self.width, bx + bw + pad), min(self.height, by + bh + pad)
            if x2 <= x1 or y2 <= y1:
                continue
            local = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            off = np.array([x1, y1], dtype=np.int32)
            lpts = pts - off
            thick = max(10, int(np.linalg.norm(pts[9] - pts[0]) * 0.24))
            # Fill palm polygon
            palm_idx = [0, 1, 5, 9, 13, 17]
            cv2.fillConvexPoly(local, lpts[palm_idx], 255)
            # Draw each finger bone cleanly so every individual finger stands out!
            for a, b in HAND_CONNECTIONS:
                pa, pb = tuple(int(v) for v in lpts[a]), tuple(int(v) for v in lpts[b])
                cv2.line(local, pa, pb, 255, thick, cv2.LINE_AA)
            found, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in found:
                if cv2.contourArea(c) >= 400:
                    c = c + off.reshape(1, 1, 2)
                    cnts.append(cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True))
            _ = hull
        return cnts

    def _stamp_pastel_contours_fast(
        self, contours_full: List[np.ndarray], color_bgr: Tuple[int, int, int]
    ) -> None:
        if not contours_full:
            return
        all_pts = np.vstack(contours_full).reshape(-1, 2)
        bx1 = max(0, int(np.min(all_pts[:, 0])) - 5)
        by1 = max(0, int(np.min(all_pts[:, 1])) - 5)
        bx2 = min(self.width, int(np.max(all_pts[:, 0])) + 6)
        by2 = min(self.height, int(np.max(all_pts[:, 1])) + 6)
        if bx2 <= bx1 or by2 <= by1:
            return

        offset = np.array([[[bx1, by1]]], dtype=np.int32)
        local_cnts = [c - offset for c in contours_full]

        canvas_roi = self.pastel_canvas[by1:by2, bx1:bx2]
        alpha_roi = self.pastel_alpha[by1:by2, bx1:bx2]
        local_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        cv2.drawContours(local_mask, local_cnts, -1, 255, thickness=cv2.FILLED)

        shadow_color = brighten_bgr(color_bgr, 0.78)
        cv2.drawContours(canvas_roi, local_cnts, -1, shadow_color, thickness=cv2.FILLED)
        inner = cv2.erode(local_mask, self._k3, iterations=1)
        canvas_roi[inner > 0] = color_bgr
        cv2.drawContours(canvas_roi, local_cnts, -1, OUTLINE_COLOR_BGR, thickness=2, lineType=cv2.LINE_AA)

        alpha_roi[local_mask > 0] = 255
        if self.fade_mode:
            self.pastel_fade_f[by1:by2, bx1:bx2][local_mask > 0] = 1.0

    # ---- Filter Implementations ----------------------------------------------

    def _apply_pastel_echo(
        self,
        roi_bgr: np.ndarray,
        hand_pts_list: List[np.ndarray],
        box: Tuple[int, int, int, int],
    ) -> np.ndarray:
        x1, y1, x2, y2 = box

        if self.fade_mode:
            fade_roi = self.pastel_fade_f[y1:y2, x1:x2]
            fade_roi *= 0.96
            self.pastel_alpha[y1:y2, x1:x2] = (fade_roi * 255.0).astype(np.uint8)

        # Prefer ultra-clean MediaPipe hand silhouettes (zero bedroom noise or confetti!)
        if hand_pts_list:
            cnts = self._build_hand_silhouette_contours(hand_pts_list)
            if cnts:
                largest = max(cnts, key=cv2.contourArea)
                m = cv2.moments(largest)
                centroid = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])) if m["m00"] > 0 else None
                moved_far = False
                if centroid is not None and self.last_stamp_centroid is not None:
                    dx = centroid[0] - self.last_stamp_centroid[0]
                    dy = centroid[1] - self.last_stamp_centroid[1]
                    moved_far = (dx * dx + dy * dy) >= 12 * 12
                elif centroid is not None:
                    moved_far = True

                if moved_far and (self.frame_count - self.last_stamp_frame) >= 1:
                    col = lerp_palette(PASTEL_PALETTE_BGR, self.color_phase)
                    self.color_phase = (self.color_phase + 0.042) % 1.0
                    self.last_stamp_frame = self.frame_count
                    self.last_stamp_centroid = centroid
                    self.stamp_queue.append((cnts, col))
                    if len(self.stamp_queue) > self.stamp_delay:
                        dc, dcol = self.stamp_queue.popleft()
                        self._stamp_pastel_contours_fast(dc, dcol)

        out = roi_bgr.copy()
        alpha_roi = self.pastel_alpha[y1:y2, x1:x2]
        canvas_roi = self.pastel_canvas[y1:y2, x1:x2]

        if self.fade_mode:
            a = (alpha_roi.astype(np.float32) / 255.0)[:, :, None]
            out = np.clip(out.astype(np.float32) * (1.0 - a) + canvas_roi.astype(np.float32) * a, 0, 255).astype(np.uint8)
        else:
            cv2.copyTo(canvas_roi, alpha_roi, out)

        # Keep live hands cleanly IN FRONT of the stacked pastel echoes
        if self.trail_layer_behind and hand_pts_list:
            live_cnts = self._build_hand_silhouette_contours(hand_pts_list)
            if live_cnts:
                local_off = np.array([[[x1, y1]]], dtype=np.int32)
                live_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                cv2.drawContours(live_mask, [c - local_off for c in live_cnts], -1, 255, cv2.FILLED)
                cv2.copyTo(roi_bgr, live_mask, out)

        return out

    def _apply_mono_bw(self, roi_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def _apply_neon_ghost(
        self,
        roi_bgr: np.ndarray,
        hand_pts_list: List[np.ndarray],
        box: Tuple[int, int, int, int],
    ) -> np.ndarray:
        x1, y1, x2, y2 = box
        neon_roi = self.neon_canvas[y1:y2, x1:x2]
        decay = 0.85 if self.fade_mode else 0.91
        cv2.convertScaleAbs(neon_roi, dst=neon_roi, alpha=decay, beta=0)

        if hand_pts_list:
            col = lerp_palette(NEON_PALETTE_BGR, self.color_phase)
            self.color_phase = (self.color_phase + 0.045) % 1.0
            off = np.array([x1, y1], dtype=np.int32)
            for pts in hand_pts_list:
                lpts = pts - off
                for a, b in HAND_CONNECTIONS:
                    cv2.line(
                        neon_roi,
                        tuple(int(v) for v in lpts[a]),
                        tuple(int(v) for v in lpts[b]),
                        col,
                        4,
                        cv2.LINE_AA,
                    )
                for tip in (4, 8, 12, 16, 20):
                    cv2.circle(neon_roi, tuple(int(v) for v in lpts[tip]), 6, col, -1, cv2.LINE_AA)
            cv2.GaussianBlur(neon_roi, (9, 9), 0, dst=neon_roi)

        dark = cv2.convertScaleAbs(roi_bgr, alpha=0.72, beta=0)
        return cv2.add(dark, neon_roi)

    @staticmethod
    def _apply_cartoon_cel(roi_bgr: np.ndarray) -> np.ndarray:
        h, w = roi_bgr.shape[:2]
        small = cv2.resize(roi_bgr, (max(1, w // 3), max(1, h // 3)))
        smooth = cv2.bilateralFilter(small, d=5, sigmaColor=65, sigmaSpace=65)
        quant = (smooth // 32) * 32 + 16
        color_up = cv2.resize(quant, (w, h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(
            cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 6
        )
        return cv2.bitwise_and(color_up, color_up, mask=edges)

    @staticmethod
    def _apply_thermal(roi_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        thermal = cv2.applyColorMap(smooth, cv2.COLORMAP_TURBO)
        _, max_val, _, max_loc = cv2.minMaxLoc(smooth)
        if max_val > 140:
            cv2.drawMarker(thermal, max_loc, (255, 255, 255), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
        return thermal

    @staticmethod
    def _apply_cyber_wireframe(roi_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 140)
        out = np.zeros_like(roi_bgr)
        out[:, :, 1] = gray // 6
        out[edges > 0] = (140, 255, 160)
        return out

    @staticmethod
    def _apply_pixel_8bit(roi_bgr: np.ndarray) -> np.ndarray:
        h, w = roi_bgr.shape[:2]
        block = max(6, min(w, h) // 38)
        small = cv2.resize(roi_bgr, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_LINEAR)
        quant = ((small // 42) * 42 + 21).astype(np.uint8)
        return cv2.resize(quant, (w, h), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def _apply_pencil_sketch(roi_bgr: np.ndarray) -> np.ndarray:
        h, w = roi_bgr.shape[:2]
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (max(1, w // 2), max(1, h // 2)))
        blur = cv2.GaussianBlur(255 - small, (15, 15), 0)
        blur_up = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
        dodge = cv2.divide(gray, np.maximum(255 - blur_up, 1), scale=255.0)
        edges = cv2.adaptiveThreshold(
            cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 7
        )
        return cv2.cvtColor(cv2.addWeighted(dodge, 0.72, edges, 0.28, 0), cv2.COLOR_GRAY2BGR)

    def _apply_glitch_mirror(self, roi_bgr: np.ndarray) -> np.ndarray:
        h, w = roi_bgr.shape[:2]
        half = max(1, w // 2)
        left = roi_bgr[:, :half]
        mirrored = np.hstack([left, cv2.flip(left, 1)])
        if mirrored.shape[1] != w:
            mirrored = cv2.resize(mirrored, (w, h))
        shift = min(w - 1, int(4 + 4 * abs(math.sin(self.frame_count * 0.14))))
        out = mirrored.copy()
        if shift > 0:
            out[:, shift:, 2] = mirrored[:, :-shift, 2]
            out[:, :-shift, 0] = mirrored[:, shift:, 0]
        return out

    @staticmethod
    def _draw_hand_skeleton(img: np.ndarray, hand_pts_list: List[np.ndarray]) -> None:
        for pts in hand_pts_list:
            for a, b in HAND_CONNECTIONS:
                cv2.line(
                    img,
                    tuple(int(v) for v in pts[a]),
                    tuple(int(v) for v in pts[b]),
                    (195, 225, 215),
                    1,
                    cv2.LINE_AA,
                )
            for idx in (4, 8, 20):
                color = (255, 255, 255) if idx in (4, 8) else (130, 235, 255)
                cv2.circle(img, tuple(int(v) for v in pts[idx]), 4, color, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_finger_polygon_border(img: np.ndarray, quad: np.ndarray, label: str, frame_w: int) -> None:
        pts = quad.reshape((-1, 1, 2))
        cv2.polylines(img, [pts], True, FINGER_BORDER_HALO_BGR, 4, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, FINGER_BORDER_WHITE_BGR, 2, cv2.LINE_AA)
        for cx, cy in quad:
            cv2.circle(img, (int(cx), int(cy)), 8, FINGER_BORDER_HALO_BGR, 1, cv2.LINE_AA)
            cv2.circle(img, (int(cx), int(cy)), 5, FINGER_BORDER_WHITE_BGR, -1, cv2.LINE_AA)
        tl_x, tl_y = int(quad[0][0]), int(quad[0][1])
        tx = max(8, min(frame_w - 220, tl_x + 8))
        ty = max(56, tl_y - 10)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 18, 22), 3, cv2.LINE_AA)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, FINGER_BORDER_WHITE_BGR, 1, cv2.LINE_AA)

    # ---- Main Frame Pipeline -------------------------------------------------

    def process_frame(
        self, frame_bgr: np.ndarray, tracking: HandTrackingResult
    ) -> np.ndarray:
        self.frame_count += 1
        h, w = frame_bgr.shape[:2]
        self.ensure_size(w, h)

        out = frame_bgr.copy()
        use_quad = self.border_mode == "fingers" and tracking.quad_active and tracking.quad is not None

        if use_quad:
            quad = np.clip(tracking.quad, [0, 0], [w - 1, h - 1]).astype(np.int32)
            x1 = max(0, int(np.min(quad[:, 0])))
            y1 = max(0, int(np.min(quad[:, 1])))
            x2 = min(w, int(np.max(quad[:, 0])) + 1)
            y2 = min(h, int(np.max(quad[:, 1])) + 1)
            if x2 - x1 < 20 or y2 - y1 < 20:
                use_quad = False
                x1, y1, x2, y2 = self.portal_box
        else:
            x1, y1, x2, y2 = self.portal_box

        roi = out[y1:y2, x1:x2]
        box = (x1, y1, x2, y2)

        if self.filter_idx == 0:
            filtered = self._apply_pastel_echo(roi, tracking.hand_points, box)
        elif self.filter_idx == 1:
            filtered = self._apply_mono_bw(roi)
        elif self.filter_idx == 2:
            filtered = self._apply_neon_ghost(roi, tracking.hand_points, box)
        elif self.filter_idx == 3:
            filtered = self._apply_cartoon_cel(roi)
        elif self.filter_idx == 4:
            filtered = self._apply_thermal(roi)
        elif self.filter_idx == 5:
            filtered = self._apply_cyber_wireframe(roi)
        elif self.filter_idx == 6:
            filtered = self._apply_pixel_8bit(roi)
        elif self.filter_idx == 7:
            filtered = self._apply_pencil_sketch(roi)
        else:
            filtered = self._apply_glitch_mirror(roi)

        if use_quad:
            local_quad = (quad - np.array([x1, y1], dtype=np.int32)).reshape((-1, 1, 2))
            poly_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, local_quad, 255, lineType=cv2.LINE_AA)
            cv2.copyTo(filtered, poly_mask, roi)
            if self.show_skeleton:
                self._draw_hand_skeleton(out, tracking.hand_points)
            self._draw_finger_polygon_border(out, quad, f"PORTAL: {FILTERS[self.filter_idx][0].upper()}", w)
        else:
            out[y1:y2, x1:x2] = filtered
            if self.show_skeleton:
                self._draw_hand_skeleton(out, tracking.hand_points)
            if self.border_mode == "fingers":
                cv2.rectangle(out, (x1, y1), (x2, y2), (210, 225, 220), 2, cv2.LINE_AA)
                for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                    cv2.circle(out, (cx, cy), 5, (235, 245, 240), -1, cv2.LINE_AA)
                hint = "HOLD UP BOTH HANDS (THUMB & INDEX) TO SNAP BORDER"
                (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
                hx = max(12, x1 + ((x2 - x1) - hw) // 2)
                hy = max(56, y1 - 10)
                cv2.putText(out, hint, (hx, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 18, 22), 3, cv2.LINE_AA)
                cv2.putText(out, hint, (hx, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 252, 245), 1, cv2.LINE_AA)
            else:
                cv2.rectangle(out, (x1, y1), (x2, y2), PORTAL_GREEN_BGR, 3, cv2.LINE_AA)
                for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                    cv2.circle(out, (cx, cy), 5, PORTAL_GREEN_BGR, -1, cv2.LINE_AA)

        return out


# ---------------------------------------------------------------------------
# UI / HUD Renderer & Mouse Interaction
# ---------------------------------------------------------------------------

class PortalUI:
    def __init__(self, engine: PortalFilterEngine) -> None:
        self.engine = engine
        self.pill_rects: List[Tuple[int, int, int, int]] = []
        self.drag_mode: Optional[str] = None
        self.drag_offset: Tuple[int, int] = (0, 0)
        self.toast_text: str = ""
        self.toast_until: float = 0.0

    def show_toast(self, text: str, duration: float = 1.6) -> None:
        self.toast_text = text
        self.toast_until = time.monotonic() + duration

    def _hit_corner(self, x: int, y: int, tol: int = 16) -> Optional[str]:
        x1, y1, x2, y2 = self.engine.portal_box
        for name, (cx, cy) in (("tl", (x1, y1)), ("tr", (x2, y1)), ("bl", (x1, y2)), ("br", (x2, y2))):
            if abs(x - cx) <= tol and abs(y - cy) <= tol:
                return name
        return None

    def handle_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            for idx, (px1, py1, px2, py2) in enumerate(self.pill_rects):
                if px1 <= x <= px2 and py1 <= y <= py2:
                    self.engine.filter_idx = idx
                    self.show_toast(f"Filter {idx + 1}: {FILTERS[idx][0]}")
                    return
            corner = self._hit_corner(x, y)
            if corner is not None:
                self.engine.border_mode = "box"
                self.drag_mode = corner
                self.show_toast("Border: Mouse Drag Box (E for Fingers)")
                return
            x1, y1, x2, y2 = self.engine.portal_box
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.engine.border_mode = "box"
                self.drag_mode = "move"
                self.drag_offset = (x - x1, y - y1)
                self.show_toast("Border: Mouse Drag Box (E for Fingers)")
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_mode is not None:
            x1, y1, x2, y2 = self.engine.portal_box
            if self.drag_mode == "move":
                bw, bh = x2 - x1, y2 - y1
                self.engine.portal_box = [x - self.drag_offset[0], y - self.drag_offset[1], x - self.drag_offset[0] + bw, y - self.drag_offset[1] + bh]
            elif self.drag_mode == "tl":
                self.engine.portal_box = [x, y, x2, y2]
            elif self.drag_mode == "tr":
                self.engine.portal_box = [x1, y, x, y2]
            elif self.drag_mode == "bl":
                self.engine.portal_box = [x, y1, x2, y]
            elif self.drag_mode == "br":
                self.engine.portal_box = [x1, y1, x, y]
            self.engine.clamp_portal_box()
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag_mode = None

    @staticmethod
    def _alpha_rect(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], alpha: float) -> None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = max(0, pt1[0]), max(0, pt1[1]), min(w, pt2[0]), min(h, pt2[1])
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        cv2.addWeighted(np.full_like(roi, color), alpha, roi, 1.0 - alpha, 0, roi)

    def draw(self, frame: np.ndarray, tracking: HandTrackingResult, fps: float, now: Optional[float] = None) -> np.ndarray:
        if now is None:
            now = time.monotonic()
        out = frame
        h, w = out.shape[:2]
        if not self.engine.show_hud:
            return out

        filter_name = FILTERS[self.engine.filter_idx][0]
        mode_tag = "Fingers" if self.engine.border_mode == "fingers" else "Box"
        bits = [f"{self.engine.filter_idx + 1}/{len(FILTERS)} {filter_name}", f"Border: {mode_tag}"]
        if self.engine.filter_idx == 0:
            bits.append("Behind" if self.engine.trail_layer_behind else "Over")
        if self.engine.filter_idx in TRAIL_FILTER_IDS:
            bits.append("Fade" if self.engine.fade_mode else "Persist")
        status_text = "  |  ".join(bits)
        (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        self._alpha_rect(out, (12, 10), (tw + 28, 38), (18, 22, 24), 0.74)
        cv2.putText(out, status_text, (20, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 248, 242), 1, cv2.LINE_AA)

        if tracking.quad_active and self.engine.border_mode == "fingers":
            g_text, g_color = "AI Hands: 2/2 LOCKED", (160, 255, 195)
        else:
            g_text = f"AI Hands: {tracking.hands_found}/2"
            g_color = (240, 250, 255) if tracking.hands_found >= 1 else (175, 200, 225)
        right_text = f"{g_text}  |  {fps:4.1f} FPS"
        (rw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        self._alpha_rect(out, (w - rw - 28, 10), (w - 12, 38), (18, 22, 24), 0.74)
        cv2.putText(out, right_text, (w - rw - 20, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.45, g_color, 1, cv2.LINE_AA)

        # Tiny hint line under top-left badge
        tip_text = "Switch Filter: Touch Thumb + Pinky  |  Clear Trails: Thumb + Middle"
        cv2.putText(out, tip_text, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (12, 14, 18), 3, cv2.LINE_AA)
        cv2.putText(out, tip_text, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 245, 232), 1, cv2.LINE_AA)

        bar_h = 44
        y_top = h - bar_h
        self._alpha_rect(out, (0, y_top), (w, h), (16, 18, 22), 0.78)
        n = len(FILTERS)
        pad_x, gap = 10, 5
        pill_w = max(52, (w - pad_x * 2 - gap * (n - 1)) // n)
        self.pill_rects = []
        for idx, (_, short_name) in enumerate(FILTERS):
            px1 = pad_x + idx * (pill_w + gap)
            py1, px2, py2 = y_top + 7, px1 + pill_w, h - 7
            self.pill_rects.append((px1, py1, px2, py2))
            is_active = idx == self.engine.filter_idx
            bg = FINGER_BORDER_WHITE_BGR if (is_active and self.engine.border_mode == "fingers") else (PORTAL_GREEN_BGR if is_active else (44, 49, 56))
            fg = (14, 18, 22) if is_active else (228, 232, 236)
            cv2.rectangle(out, (px1, py1), (px2, py2), bg, -1, cv2.LINE_AA)
            label = f"{idx + 1} {short_name}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            cv2.putText(out, label, (px1 + (pill_w - lw) // 2, py1 + (py2 - py1 + lh) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, fg, 1, cv2.LINE_AA)

        if self.toast_text and now < self.toast_until:
            (tw, _), _ = cv2.getTextSize(self.toast_text, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
            tx1, ty1 = (w - tw) // 2 - 18, 66
            self._alpha_rect(out, (tx1, ty1), (tx1 + tw + 36, ty1 + 34), (20, 24, 28), 0.86)
            cv2.rectangle(out, (tx1, ty1), (tx1 + tw + 36, ty1 + 34), FINGER_BORDER_WHITE_BGR, 1, cv2.LINE_AA)
            cv2.putText(out, self.toast_text, (tx1 + 18, ty1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 250, 255), 1, cv2.LINE_AA)

        return out


# ---------------------------------------------------------------------------
# Fast Camera Opener (MJPG + 30 FPS on Windows!)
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
    parser = argparse.ArgumentParser(description="Hand Gesture Multi-Filter Portal (MediaPipe AI)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--width", type=int, default=960, help="Capture width")
    parser.add_argument("--height", type=int, default=540, help="Capture height")
    parser.add_argument("--border", choices=["fingers", "box"], default="fingers", help="Startup border mode")
    parser.add_argument("--filter", type=int, default=2, help="Startup filter 1-9 (default 2=Mono B&W for instant feedback)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror")
    parser.add_argument("--skeleton", action="store_true", help="Show subtle hand landmark skeleton")
    args = parser.parse_args()

    try:
        tracker = MediaPipeHandTracker(MODEL_PATH)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print(f"[ERROR] Could not open webcam index {args.camera}. Try --camera 1.")
        tracker.close()
        return 1

    ok, sample = cap.read()
    if not ok or sample is None:
        print("[ERROR] Webcam opened but returned no frames.")
        cap.release()
        tracker.close()
        return 1

    h, w = sample.shape[:2]
    engine = PortalFilterEngine(w, h)
    engine.mirror = not args.no_mirror
    engine.border_mode = args.border
    engine.filter_idx = max(0, min(len(FILTERS) - 1, args.filter - 1))
    engine.show_skeleton = args.skeleton
    ui = PortalUI(engine)

    window_name = "Hand Gesture Multi-Filter Portal"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(1280, max(960, w)), min(720, max(540, h)))
    cv2.setMouseCallback(window_name, ui.handle_mouse)

    captures_dir = Path("captures")
    prev_time = time.monotonic()
    fps = 30.0

    print("\n=== Hand Gesture Multi-Filter Portal (MediaPipe 21-Point AI) ===")
    print("  Raise BOTH hands (thumb & index) -> live 4-corner fingertip portal!")
    print("  Touch THUMB + PINKY              -> cycle to next filter (1-9)")
    print("  Touch THUMB + MIDDLE             -> clear trail canvas")
    print("  Keys: 1-9 Filters | N/P Next/Prev | E Fingers/Box | D Skeleton | C Clear | L Layer | F Fade | S Save | Q Quit\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if engine.mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = fps * 0.88 + (1.0 / dt) * 0.12

            tracking = tracker.process(frame, now=now)

            if tracking.triggered_action == "NEXT_FILTER":
                engine.filter_idx = (engine.filter_idx + 1) % len(FILTERS)
                ui.show_toast(f"Filter {engine.filter_idx + 1}: {FILTERS[engine.filter_idx][0]}")
            elif tracking.triggered_action == "CLEAR":
                engine.clear_trails()
                ui.show_toast("Trail canvas cleared")

            output = engine.process_frame(frame, tracking)
            output = ui.draw(output, tracking, fps, now=now)
            cv2.imshow(window_name, output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if idx < len(FILTERS):
                    engine.filter_idx = idx
                    ui.show_toast(f"Filter {idx + 1}: {FILTERS[idx][0]}")
            elif key in (ord("n"), ord("N")):
                engine.filter_idx = (engine.filter_idx + 1) % len(FILTERS)
                ui.show_toast(f"Filter {engine.filter_idx + 1}: {FILTERS[engine.filter_idx][0]}")
            elif key in (ord("p"), ord("P")):
                engine.filter_idx = (engine.filter_idx - 1) % len(FILTERS)
                ui.show_toast(f"Filter {engine.filter_idx + 1}: {FILTERS[engine.filter_idx][0]}")
            elif key in (ord("e"), ord("E")):
                engine.border_mode = "box" if engine.border_mode == "fingers" else "fingers"
                tracker.reset_border()
                ui.show_toast(f"Border Mode: {'Fingers (2 Hands)' if engine.border_mode == 'fingers' else 'Mouse Drag Box'}")
            elif key in (ord("d"), ord("D")):
                engine.show_skeleton = not engine.show_skeleton
                ui.show_toast(f"Skeleton: {'ON' if engine.show_skeleton else 'OFF'}")
            elif key in (ord("c"), ord("C")):
                engine.clear_trails()
                ui.show_toast("Trail canvas cleared")
            elif key in (ord("l"), ord("L")):
                engine.trail_layer_behind = not engine.trail_layer_behind
                ui.show_toast(f"Trail Layer: {'Behind You' if engine.trail_layer_behind else 'Over Live'}")
            elif key in (ord("f"), ord("F")):
                engine.fade_mode = not engine.fade_mode
                ui.show_toast(f"Trail Mode: {'Fade' if engine.fade_mode else 'Persist'}")
            elif key in (ord("b"), ord("B")):
                engine.reset_background()
                ui.show_toast("Background reset")
            elif key in (ord("h"), ord("H")):
                engine.show_hud = not engine.show_hud
            elif key in (ord("m"), ord("M")):
                engine.mirror = not engine.mirror
                ui.show_toast(f"Mirror: {'ON' if engine.mirror else 'OFF'}")
            elif key in (ord("r"), ord("R")):
                engine.reset_portal_box()
                tracker.reset_border()
                ui.show_toast("Portal reset")
            elif key in (ord("s"), ord("S")):
                captures_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = captures_dir / f"capture_{stamp}.png"
                cv2.imwrite(str(path), output)
                ui.show_toast(f"Saved {path.name}")
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
