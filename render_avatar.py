import json
import sys

import cv2
import numpy as np

INPUT_JSON   = "landmarks.json"
INPUT_VIDEO  = "recorded_video.mp4"
OUTPUT_VIDEO = "avatar_video.mp4"

# ---------------------------------------------------------------------------
# Colour palette  (BGR)
# ---------------------------------------------------------------------------
BG       = (230, 225, 218)
OUTLINE  = ( 35,  30,  28)
SKIN     = (175, 150, 130)
SKIN_SH  = (148, 123, 103)
SKIN_HI  = (205, 182, 162)
HAIR     = ( 55,  45,  38)
SHIRT    = (148,  98,  68)
SHIRT_SH = (118,  73,  48)
PANTS    = ( 80,  65,  52)
PANTS_SH = ( 60,  48,  38)
SHOE     = ( 48,  40,  35)
EYE_W    = (250, 250, 248)
IRIS     = ( 80,  55,  38)
PUPIL    = ( 28,  22,  18)
MOUTH_C  = (110,  72,  62)
LIP      = (140,  92,  80)

LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def capsule(img, pt1, pt2, fill, half_w, ow=3):
    """Filled capsule with outline. half_w = half the limb thickness."""
    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    L = np.hypot(dx, dy)
    if L < 1:
        cv2.circle(img, pt1, half_w + ow, OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(img, pt1, half_w,      fill,    -1, cv2.LINE_AA)
        return

    def rect_pts(hw):
        px_ = int(-dy / L * hw)
        py_ = int( dx / L * hw)
        return np.array([
            [pt1[0]+px_, pt1[1]+py_],
            [pt2[0]+px_, pt2[1]+py_],
            [pt2[0]-px_, pt2[1]-py_],
            [pt1[0]-px_, pt1[1]-py_],
        ], np.int32)

    hw_out = half_w + ow
    cv2.fillPoly(img, [rect_pts(hw_out)], OUTLINE)
    cv2.circle(img, pt1, hw_out, OUTLINE, -1, cv2.LINE_AA)
    cv2.circle(img, pt2, hw_out, OUTLINE, -1, cv2.LINE_AA)
    cv2.fillPoly(img, [rect_pts(half_w)], fill)
    cv2.circle(img, pt1, half_w, fill, -1, cv2.LINE_AA)
    cv2.circle(img, pt2, half_w, fill, -1, cv2.LINE_AA)


def filled_poly(img, pts, fill, ow=3):
    arr = np.array(pts, np.int32)
    cv2.fillPoly(img, [arr], fill)
    cv2.polylines(img, [arr], True, OUTLINE, ow, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Face features
# ---------------------------------------------------------------------------
def draw_face(img, pose, w, h, head_r):
    def px(i):
        return (int(pose[i][0] * w), int(pose[i][1] * h))

    nose  = px(0)
    l_eye = px(2)    # LEFT_EYE
    r_eye = px(5)    # RIGHT_EYE
    m_l   = px(9)    # MOUTH_LEFT
    m_r   = px(10)   # MOUTH_RIGHT

    eye_r   = max(6, head_r // 7)
    pupil_r = max(3, eye_r * 6 // 10)
    brow_t  = max(2, eye_r // 3)

    # eyebrows
    for eye_pt in (l_eye, r_eye):
        sign  = -1 if eye_pt[0] < nose[0] else 1
        brow_y = eye_pt[1] - eye_r - brow_t * 2
        bl = (eye_pt[0] - eye_r,           brow_y + brow_t * sign)
        br = (eye_pt[0] + eye_r,           brow_y - brow_t * sign)
        cv2.line(img, bl, br, HAIR, brow_t + 2, cv2.LINE_AA)

    # eyes
    for eye_pt in (l_eye, r_eye):
        cv2.circle(img, eye_pt, eye_r + 2, OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(img, eye_pt, eye_r,     EYE_W,   -1, cv2.LINE_AA)
        cv2.circle(img, eye_pt, pupil_r + 1, IRIS,  -1, cv2.LINE_AA)
        cv2.circle(img, eye_pt, pupil_r,    PUPIL,  -1, cv2.LINE_AA)
        hl = (eye_pt[0] - pupil_r // 3, eye_pt[1] - pupil_r // 3)
        cv2.circle(img, hl, max(1, pupil_r // 3), (230, 230, 230), -1, cv2.LINE_AA)

    # nose
    nose_tip = (nose[0], nose[1] + eye_r // 3)
    nose_w   = max(4, eye_r * 2 // 3)
    nose_h   = max(3, nose_w // 2)
    cv2.ellipse(img, nose_tip, (nose_w, nose_h), 0, 0, 360, SKIN_SH, -1, cv2.LINE_AA)
    for dx in (-nose_w // 2, nose_w // 2):
        cv2.circle(img, (nose_tip[0] + dx, nose_tip[1]),
                   max(1, nose_w // 5), OUTLINE, -1, cv2.LINE_AA)

    # mouth
    mid_m   = ((m_l[0] + m_r[0]) // 2, (m_l[1] + m_r[1]) // 2)
    mouth_w = max(8, abs(m_r[0] - m_l[0]) // 2)
    mouth_h = max(4, mouth_w // 2)
    cv2.ellipse(img, mid_m, (mouth_w, mouth_h // 2),
                0, 0, 180, LIP, -1, cv2.LINE_AA)
    cv2.ellipse(img, mid_m, (mouth_w, mouth_h),
                0, 0, 180, MOUTH_C, 2, cv2.LINE_AA)
    cv2.line(img, m_l, m_r, MOUTH_C, 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Hands
# ---------------------------------------------------------------------------
FINGER_CHAINS = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]
PALM_VERTS = [0, 5, 9, 13, 17]   # wrist + finger bases


def draw_hand(img, hand_data, w, h):
    if not hand_data:
        return

    def px(i):
        return (int(hand_data[i][0] * w), int(hand_data[i][1] * h))

    wrist   = px(0)
    mid_mcp = px(9)
    scale   = max(12, int(np.hypot(mid_mcp[0]-wrist[0], mid_mcp[1]-wrist[1])))
    fw      = max(4, scale // 7)

    filled_poly(img, [px(i) for i in PALM_VERTS], SKIN, ow=2)

    for chain in reversed(FINGER_CHAINS):
        prev = px(chain[0])
        for idx in chain[1:]:
            curr = px(idx)
            capsule(img, prev, curr, SKIN, fw, ow=2)
            prev = curr

    # fingertip and knuckle details
    for chain in FINGER_CHAINS:
        tip = px(chain[-1])
        cv2.circle(img, tip, fw,     SKIN,    -1, cv2.LINE_AA)
        cv2.circle(img, tip, fw - 1, SKIN_HI, -1, cv2.LINE_AA)
        for idx in chain[:-1]:
            cv2.circle(img, px(idx), max(2, fw // 2), SKIN_SH, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Full avatar frame
# ---------------------------------------------------------------------------
def draw_avatar(frame_data: dict, h: int, w: int) -> np.ndarray:
    canvas = np.full((h, w, 3), BG, dtype=np.uint8)

    pose   = frame_data.get("pose")
    l_hand = frame_data.get("left_hand")
    r_hand = frame_data.get("right_hand")

    if not pose:
        return canvas

    def px(i):
        return (int(pose[i][0] * w), int(pose[i][1] * h))

    # ── Proportional sizing ────────────────────────────────────────────────
    ls, rs    = px(11), px(12)
    sw        = max(60, int(np.hypot(rs[0]-ls[0], rs[1]-ls[1])))
    head_r    = max(22, sw * 40 // 100)
    W_UA      = max(8,  sw * 20 // 100)
    W_FA      = max(7,  sw * 17 // 100)
    W_NECK    = max(6,  sw * 13 // 100)
    W_TH      = max(10, sw * 27 // 100)
    W_SH      = max(8,  sw * 21 // 100)
    W_FOOT    = max(5,  sw * 11 // 100)

    nose_pt   = px(0)
    lhip, rhip = px(23), px(24)
    l_ear, r_ear = px(7), px(8)
    mid_shldr = ((ls[0]+rs[0])//2, (ls[1]+rs[1])//2)
    neck_top  = (nose_pt[0], nose_pt[1] + head_r - 4)
    ear_r     = max(5, head_r // 4)

    # ── 1. Hair (behind head) ─────────────────────────────────────────────
    hair_c = (nose_pt[0], nose_pt[1] - head_r // 5)
    cv2.circle(canvas, hair_c, int(head_r * 1.15) + 3, OUTLINE, -1, cv2.LINE_AA)
    cv2.circle(canvas, hair_c, int(head_r * 1.15),     HAIR,    -1, cv2.LINE_AA)

    # ── 2. Ears (between hair and head) ───────────────────────────────────
    for ear_pt in (l_ear, r_ear):
        cv2.circle(canvas, ear_pt, ear_r + 3, OUTLINE,  -1, cv2.LINE_AA)
        cv2.circle(canvas, ear_pt, ear_r,     SKIN,     -1, cv2.LINE_AA)
        cv2.circle(canvas, ear_pt, ear_r // 2, SKIN_SH, -1, cv2.LINE_AA)

    # ── 3. Legs ───────────────────────────────────────────────────────────
    for hip, knee, ankle, foot in ((23,25,27,31), (24,26,28,32)):
        if all(i < len(pose) for i in (hip, knee, ankle, foot)):
            capsule(canvas, px(hip),   px(knee),  PANTS,    W_TH,   3)
            capsule(canvas, px(knee),  px(ankle), PANTS_SH, W_SH,   3)
            capsule(canvas, px(ankle), px(foot),  SHOE,     W_FOOT, 2)

    # ── 4. Torso ──────────────────────────────────────────────────────────
    torso_pts = [
        (ls[0]   - W_UA,       ls[1]),
        (rs[0]   + W_UA,       rs[1]),
        (rhip[0] + W_TH // 2, rhip[1]),
        (lhip[0] - W_TH // 2, lhip[1]),
    ]
    filled_poly(canvas, torso_pts, SHIRT, ow=3)

    # ── 5. Arms ───────────────────────────────────────────────────────────
    capsule(canvas, ls,    px(13), SHIRT_SH, W_UA, 3)   # left upper (sleeve)
    capsule(canvas, rs,    px(14), SHIRT_SH, W_UA, 3)   # right upper
    capsule(canvas, px(13), px(15), SKIN,   W_FA, 3)    # left forearm
    capsule(canvas, px(14), px(16), SKIN,   W_FA, 3)    # right forearm

    # ── 6. Neck ───────────────────────────────────────────────────────────
    capsule(canvas, mid_shldr, neck_top, SKIN, W_NECK, 3)

    # ── 7. Head circle ────────────────────────────────────────────────────
    cv2.circle(canvas, nose_pt, head_r + 3, OUTLINE, -1, cv2.LINE_AA)
    cv2.circle(canvas, nose_pt, head_r,     SKIN,    -1, cv2.LINE_AA)
    # subtle cheek blush
    for dx in (-head_r * 5 // 12, head_r * 5 // 12):
        bpt = (nose_pt[0] + dx, nose_pt[1] + head_r // 6)
        overlay = canvas.copy()
        cv2.circle(overlay, bpt, head_r // 5, (160, 130, 165), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
    cv2.circle(canvas, nose_pt, head_r, OUTLINE, 3, cv2.LINE_AA)

    # ── 8. Face features ──────────────────────────────────────────────────
    draw_face(canvas, pose, w, h, head_r)

    # ── 9. Hands ──────────────────────────────────────────────────────────
    draw_hand(canvas, l_hand, w, h)
    draw_hand(canvas, r_hand, w, h)

    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        with open(INPUT_JSON) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {INPUT_JSON} not found. Run process.py first.")
        sys.exit(1)

    fps: float   = data["fps"]
    frames: list = data["frames"]
    width: int   = data["width"]
    height: int  = data["height"]
    total: int   = len(frames)

    orig_cap = cv2.VideoCapture(INPUT_VIDEO)
    if not orig_cap.isOpened():
        print(f"Error: cannot open {INPUT_VIDEO}")
        sys.exit(1)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width * 2, height))

    print(f"Rendering {total} frames → {OUTPUT_VIDEO}")

    for i, frame_data in enumerate(frames):
        avatar = draw_avatar(frame_data, height, width)
        ret, orig = orig_cap.read()
        if not ret:
            break

        cv2.putText(orig,   "Original", (12, height - 14),
                    LABEL_FONT, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(avatar, "Avatar",   (12, height - 14),
                    LABEL_FONT, 0.7, OUTLINE,         2, cv2.LINE_AA)

        out.write(np.hstack([orig, avatar]))

        if (i + 1) % 30 == 0 or (i + 1) == total:
            print(f"  {i+1}/{total} frames ({(i+1)/total*100:.0f}%)", end="\r")

    orig_cap.release()
    out.release()
    print(f"\nDone → {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
