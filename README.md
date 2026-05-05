# MediaPipe Avatar Motion Capture

A Python pipeline that records a webcam video, extracts full-body and finger joint positions using **MediaPipe**, and generates a side-by-side output video where a 2D cartoon avatar mirrors every movement in real time.

Two avatar rendering styles are available: a **neon glow** style and a **flat cartoon** style.

---

## How It Works

The pipeline runs in three sequential steps. Steps 1 and 2 are shared; Step 3 offers two independent rendering scripts:

```
record.py  →  recorded_video.mp4
    ↓
process.py  →  landmarks.json
    ↓
    ├── render_avatar.py   →  avatar_video.mp4   (neon glow)
    └── render_avatar2.py  →  avatar_video2.mp4  (flat cartoon)
```

---

### Step 1 — `record.py`

Opens the webcam and lets you record a clip.

- Press **`r`** to start recording (a red dot appears in the corner).
- Press **`s`** to stop and save → `recorded_video.mp4`.
- Press **`q`** to quit without saving.

**Tips for best results:** stand far enough back that your full body (or at least torso + arms + hands) is visible. Good, even lighting helps MediaPipe detect hands reliably.

---

### Step 2 — `process.py`

Reads `recorded_video.mp4` and passes every frame through **MediaPipe's pose and hand landmark detectors**:

- **Pose landmarker** — 33 landmarks covering the full body (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles, feet).
- **Hand landmarker** — 21 landmarks per hand (wrist + 5 × 4 finger joints), run for both hands simultaneously.

All landmarks are stored as normalised `[x, y, z, visibility]` coordinates in `landmarks.json`, along with video metadata (fps, resolution). A detection-rate summary is printed at the end.

> On first run, two model files (~30 MB each) are automatically downloaded from Google's MediaPipe model repository into a local `models/` folder. This is a one-time download.

Example output:

```
Video: 1280x720, 30.0 fps, ~300 frames
Processing with MediaPipe Tasks API…
  300/300 frames (100%)
Done. 300 frames → landmarks.json
  Pose:        295/300 (98%)
  Left hand:   210/300 (70%)
  Right hand:  198/300 (66%)
```

Hand detection rates below ~50% usually mean the hands were out of frame or occluded — re-record with hands more visible to improve this.

---

### Step 3 — Rendering the avatar

Run either script (or both) after `process.py`. Each reads the same `landmarks.json` and `recorded_video.mp4`, so you do not need to re-record or re-process to switch styles.

```bash
python render_avatar.py    # → avatar_video.mp4
python render_avatar2.py   # → avatar_video2.mp4
```

Both scripts produce a side-by-side video at the same resolution and frame rate as the original recording:

```
┌─────────────────────┬─────────────────────┐
│                     │                     │
│   Original webcam   │    2D avatar        │
│      footage        │    (body+fingers)   │
│                     │                     │
│      Original       │       Avatar        │
└─────────────────────┴─────────────────────┘
```

---

## Avatar Styles

### `render_avatar.py` — Neon Glow

A motion-capture visualisation style with a dark background and luminous coloured segments.

---

### `render_avatar2.py` — Flat Cartoon

A flat-design illustration style.

---

## Requirements

- Python 3.10 or later
- A working webcam

Install dependencies:

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---|---|
| `opencv-python` | Webcam capture, video I/O, all drawing |
| `mediapipe` | Pose and hand landmark detection |
| `numpy` | Coordinate maths |

---

## Project Structure

```
mediapipe-avatar-mocap/
├── record.py           # Step 1 — webcam recording
├── process.py          # Step 2 — MediaPipe landmark extraction
├── render_avatar.py    # Step 3a — neon glow avatar
├── render_avatar2.py   # Step 3b — flat cartoon avatar
├── requirements.txt    # Python dependencies
└── .gitignore
```

---

## Notes

- **MediaPipe version** — This project uses the Tasks API introduced in MediaPipe 0.10. The legacy `mediapipe.solutions` API (used in older tutorials) is not supported in 0.10+.
- **Coordinate system** — All landmark coordinates are normalised (0–1) relative to the frame width/height. Both avatars scale automatically to the recording resolution.
- **Hand chirality** — MediaPipe's Tasks API labels hands from the image's perspective (mirrored). `process.py` corrects for this so left/right assignments match the person's anatomy.
- **Performance** — Both rendering scripts are CPU-only and run at roughly 15–30 frames per second on a modern laptop. For longer recordings the render step may take a few minutes.
