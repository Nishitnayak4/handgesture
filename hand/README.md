# Hand Gesture Projects (MediaPipe 21-Point AI)

Three separate real-time Python webcam apps powered by **Google MediaPipe 1.5.0 (`hand_landmarker.task`)** + **OpenCV + NumPy** (+ **sounddevice** for live audio synthesis):

1. **Page 1 — Multi-Filter Finger Portal:** `hand_gesture_filters.py`
2. **Page 2 — Spotify Hand Swipe Controller:** `spotify_gesture_controller.py`
3. **Page 3 — Hand Gesture Music Studio (Bass / Beat / Auto-Tune / Melody):** `music_studio_gesture.py`

---

## Page 3: Hand Gesture Music Studio

Play and shape a live soundtrack directly with both hands — 808 **Bass**, 16-step **Beat** sequencer (`TRAP`, `LO-FI`, `HOUSE`), **Auto-Tune** scale lock, and **Melody** lead with stereo echo and live waveform visualizer.

### Run
```powershell
cd "c:\Users\Nishit\OneDrive\Desktop\hand"
python music_studio_gesture.py
```

### Hand Controls
- **LEFT HAND (Bass & Beat):**
  - **UP / DOWN** → Bass volume & sub-filter punch
  - **LEFT / RIGHT** → Chord root note (`C2`, `G#1`, `D#2`, `A#1`)
  - **Pinch (Thumb + Index)** → Toggle Beat ON / OFF
- **RIGHT HAND (Auto-Tune Melody):**
  - **LEFT / RIGHT** → Pitch across 2 octaves (vertical scale grid)
  - **UP / DOWN** → Melody volume & brightness
  - **Pinch (Thumb + Index)** → Toggle Auto-Tune ON / OFF

### Keyboard & Clickable Bar
- `Space` Beat ON/OFF · `B` Cycle beat style · `A` Auto-Tune ON/OFF · `T` Cycle scale · `[` / `]` BPM · `1` Mute Bass · `2` Mute Melody · `D` Skeleton · `M` Mirror · `Q`/`Esc` Quit

---

## Page 2: Spotify Hand Swipe Controller

Control **real Spotify playback** on Windows using hand swipes — direct `Spotify.exe` targeting (`WM_APPCOMMAND`) + extended `SendInput` media keys.

### Run
```powershell
python spotify_gesture_controller.py
```
- **Swipe RIGHT** → Next Track (`SWIPE READY` re-arm lock prevents return-hand skips!)
- **Swipe LEFT** → Previous Track
- **Swipe UP / DOWN** → Volume Up / Down
- **Pinch (Thumb + Index)** → Play / Pause

---

## Page 1: Hand Gesture Multi-Filter Portal

Opens directly in **Finger Border Mode** with **9 interactive filters** (`1` Pastel Echo, `2` Mono B&W, `3` Neon Ghost, `4` Cartoon Cel, `5` Thermal, `6` Cyber Wireframe, `7` Pixel 8-Bit, `8` Pencil Sketch, `9` Glitch Mirror).

### Run
```powershell
python hand_gesture_filters.py
```
- **Raise BOTH hands (Thumb + Index tips)** → Live 4-corner white filter portal anchored to your fingertips
- **Touch Thumb + Pinky** → Next filter (`1`–`9`)
- **Touch Thumb + Middle** → Clear trail canvas
