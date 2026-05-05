"""
render_avatar2.py — Avatar styled after the flat-design cartoon character:
  spiky orange hair · cream polo shirt · brown pants · dark shoes · no outlines
Reads landmarks.json + recorded_video.mp4 → avatar_video2.mp4
"""

import json
import sys

import cv2
import numpy as np

INPUT_JSON   = "landmarks.json"
INPUT_VIDEO  = "recorded_video.mp4"
OUTPUT_VIDEO = "avatar_video2.mp4"

# ── Palette (BGR) ─────────────────────────────────────────────────────────────
BG        = (255, 255, 255)   # white background
SKIN      = (155, 178, 218)   # warm peach  (RGB 218,178,155)
SKIN_SH   = (135, 155, 196)   # skin shadow
SKIN_HI   = (175, 198, 232)   # skin highlight
CHEEK     = (175, 168, 232)   # pink blush  (RGB 232,168,175)
HAIR      = ( 22,  88, 210)   # orange-red  (RGB 210, 88, 22)
HAIR_HI   = ( 35, 110, 230)   # slightly lighter for inner spikes
SHIRT     = (218, 233, 240)   # cream/off-white (RGB 240,233,218)
SHIRT_SH  = (195, 210, 218)   # sleeve shadow
COLLAR    = (245, 248, 252)   # near-white collar
PANTS     = ( 58,  82, 138)   # medium brown (RGB 138, 82, 58)
PANTS_SH  = ( 40,  60, 108)   # darker lower legs
SHOE      = ( 48,  50,  56)   # dark charcoal
EYE_COL   = ( 30,  28,  42)   # near-black eye
BROW_COL  = ( 28,  25,  40)   # dark eyebrow
SMILE_COL = (108,  80,  74)   # mouth line
KNUCKLE   = (112, 132, 172)   # darker warm tone for joint rings

LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX


# ── Primitives ────────────────────────────────────────────────────────────────

def scap(img, pt1, pt2, color, hw):
    """Smooth borderless filled capsule."""
    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    L = np.hypot(dx, dy)
    if L < 1:
        cv2.circle(img, pt1, hw, color, -1, cv2.LINE_AA)
        return
    px_ = int(-dy / L * hw)
    py_ = int( dx / L * hw)
    corners = np.array([
        [pt1[0]+px_, pt1[1]+py_],
        [pt2[0]+px_, pt2[1]+py_],
        [pt2[0]-px_, pt2[1]-py_],
        [pt1[0]-px_, pt1[1]-py_],
    ], np.int32)
    cv2.fillPoly(img, [corners], color)
    cv2.polylines(img, [corners], True, color, 2, cv2.LINE_AA)  # smooth edges
    cv2.circle(img, pt1, hw, color, -1, cv2.LINE_AA)
    cv2.circle(img, pt2, hw, color, -1, cv2.LINE_AA)


def soft_poly(img, pts, color):
    """Filled polygon with antialiased edges in the same colour."""
    arr = np.array(pts, np.int32)
    cv2.fillPoly(img, [arr], color)
    cv2.polylines(img, [arr], True, color, 2, cv2.LINE_AA)


def spike(img, bx, by, tx, ty, hw, color):
    """Single triangular hair spike from base (bx,by) to tip (tx,ty)."""
    dx, dy = tx - bx, ty - by
    L = np.hypot(dx, dy)
    if L < 1:
        return
    px_ = int(-dy / L * hw)
    py_ = int( dx / L * hw)
    pts = np.array([[bx+px_, by+py_], [tx, ty], [bx-px_, by-py_]], np.int32)
    cv2.fillPoly(img, [pts], color)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)


# ── Hair ──────────────────────────────────────────────────────────────────────

def draw_hair(img, cx, cy, r):
    """
    Spiky swept orange hair:
    — a large rounded blob for the hair mass
    — individual spike triangles at varying angles
    — a front-sweeping spike that overlaps the forehead
    """
    # Main hair blob (sits slightly up and right of head centre)
    blob = (cx + int(r * 0.05), cy - int(r * 0.30))
    cv2.circle(img, blob, int(r * 1.05), HAIR, -1, cv2.LINE_AA)

    # Back-spikes (drawn before head circle so head covers their bases)
    back_spikes = [
        # (base_x_f, base_y_f, tip_x_f, tip_y_f, hw_f)  — all factors of r
        (-0.55, -0.72, -0.72, -1.82, 0.25),
        (-0.12, -0.88, -0.18, -2.05, 0.27),
        ( 0.32, -0.80,  0.52, -1.92, 0.25),
        ( 0.78, -0.58,  1.08, -1.52, 0.23),
        ( 1.08, -0.28,  1.38, -0.92, 0.21),
    ]
    for bxf, byf, txf, tyf, hwf in back_spikes:
        spike(img,
              cx + int(bxf*r), cy + int(byf*r),
              cx + int(txf*r), cy + int(tyf*r),
              int(hwf*r), HAIR)


def draw_hair_front_spike(img, cx, cy, r):
    """The front-most spike that sweeps over the forehead (drawn after head)."""
    spike(img,
          cx - int(r * 0.18), cy - int(r * 0.65),
          cx + int(r * 0.55), cy - int(r * 1.45),
          int(r * 0.19), HAIR)
    # Slightly lighter inner detail
    spike(img,
          cx - int(r * 0.12), cy - int(r * 0.72),
          cx + int(r * 0.48), cy - int(r * 1.38),
          int(r * 0.09), HAIR_HI)


# ── Face ──────────────────────────────────────────────────────────────────────

def draw_face(img, pose, w, h, head_r, cx, cy):
    def px(i):
        return (int(pose[i][0] * w), int(pose[i][1] * h))

    l_eye = px(2)    # LEFT_EYE
    r_eye = px(5)    # RIGHT_EYE
    m_l   = px(9)    # MOUTH_LEFT
    m_r   = px(10)   # MOUTH_RIGHT

    eye_r = max(4, head_r // 9)

    # — cheek blush (transparent) —
    for dx_f in (-0.38, 0.38):
        bc = (cx + int(dx_f * head_r), cy + int(0.20 * head_r))
        overlay = img.copy()
        cv2.circle(overlay, bc, max(4, head_r // 5), CHEEK, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.30, img, 0.70, 0, img)

    # — eyebrows: short thick strokes, slight arch —
    for eye_pt in (l_eye, r_eye):
        is_left = eye_pt[0] < cx
        arch    = 2 if is_left else -2
        bl = (eye_pt[0] - eye_r,     eye_pt[1] - eye_r - 3 + arch)
        br = (eye_pt[0] + eye_r,     eye_pt[1] - eye_r - 3 - arch)
        cv2.line(img, bl, br, BROW_COL, max(2, eye_r // 2 + 1), cv2.LINE_AA)

    # — eyes: filled dark circles with a tiny specular dot —
    for eye_pt in (l_eye, r_eye):
        cv2.circle(img, eye_pt, eye_r,     EYE_COL,         -1, cv2.LINE_AA)
        hl = (eye_pt[0] - max(1, eye_r//3), eye_pt[1] - max(1, eye_r//3))
        cv2.circle(img, hl, max(1, eye_r // 4), (228, 228, 224), -1, cv2.LINE_AA)

    # — smile: simple shallow arc —
    mid_m   = ((m_l[0]+m_r[0])//2, (m_l[1]+m_r[1])//2)
    sm_w    = max(6, abs(m_r[0]-m_l[0]) // 2)
    sm_h    = max(3, sm_w // 3)
    cv2.ellipse(img, mid_m, (sm_w, sm_h), 0, 0, 180,
                SMILE_COL, max(2, head_r // 18), cv2.LINE_AA)


# ── Hands ─────────────────────────────────────────────────────────────────────

_FINGER_CHAINS = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]
_PALM_IDX = [0, 5, 9, 13, 17]


def draw_hand(img, hand_data, w, h):
    if not hand_data:
        return

    def px(i):
        return (int(hand_data[i][0] * w), int(hand_data[i][1] * h))

    wrist   = px(0)
    mid_mcp = px(9)
    scale   = max(12, int(np.hypot(mid_mcp[0]-wrist[0], mid_mcp[1]-wrist[1])))
    fw      = max(4, scale // 7)

    # Palm
    soft_poly(img, [px(i) for i in _PALM_IDX], SKIN)

    # Finger capsules
    for chain in reversed(_FINGER_CHAINS):
        prev = px(chain[0])
        for idx in chain[1:]:
            curr = px(idx)
            scap(img, prev, curr, SKIN, fw)
            prev = curr

    # Knuckle rings at every joint (all landmarks except wrist)
    # Outer dark ring → inner skin cap → tiny highlight
    joint_indices = [j for chain in _FINGER_CHAINS for j in chain]
    for idx in joint_indices:
        pt = px(idx)
        is_tip = idx in {4, 8, 12, 16, 20}
        outer_r = fw + 2
        inner_r = max(2, fw - 1)
        cap_r   = max(1, fw - 3)
        cv2.circle(img, pt, outer_r, KNUCKLE, -1, cv2.LINE_AA)
        cv2.circle(img, pt, inner_r, SKIN,    -1, cv2.LINE_AA)
        if is_tip:
            # fingertips get a brighter skin highlight to look rounded
            cv2.circle(img, pt, cap_r, SKIN_SH, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, pt, cap_r, SKIN_HI, -1, cv2.LINE_AA)


# ── Full avatar frame ─────────────────────────────────────────────────────────

def draw_avatar(frame_data: dict, h: int, w: int) -> np.ndarray:
    canvas = np.full((h, w, 3), BG, dtype=np.uint8)

    pose   = frame_data.get("pose")
    l_hand = frame_data.get("left_hand")
    r_hand = frame_data.get("right_hand")

    if not pose:
        return canvas

    def px(i):
        return (int(pose[i][0] * w), int(pose[i][1] * h))

    # ── Proportional sizes ────────────────────────────────────────────────
    ls, rs  = px(11), px(12)
    sw      = max(60, int(np.hypot(rs[0]-ls[0], rs[1]-ls[1])))
    head_r  = max(22, sw * 42 // 100)
    W_UA    = max(8,  sw * 21 // 100)   # upper arm half-width
    W_FA    = max(7,  sw * 17 // 100)   # forearm
    W_NECK  = max(6,  sw * 13 // 100)
    W_TH    = max(10, sw * 28 // 100)   # thigh
    W_SH    = max(8,  sw * 22 // 100)   # shin
    W_FOOT  = max(6,  sw * 13 // 100)

    nose_pt  = px(0)
    cx, cy   = nose_pt
    lhip     = px(23)
    rhip     = px(24)
    mid_sh   = ((ls[0]+rs[0])//2, (ls[1]+rs[1])//2)
    neck_top = (cx, cy + head_r - 4)

    # ── 1. Hair blob (behind everything) ─────────────────────────────────
    draw_hair(canvas, cx, cy, head_r)

    # ── 2. Legs ───────────────────────────────────────────────────────────
    for hip, knee, ankle, foot in ((23, 25, 27, 31), (24, 26, 28, 32)):
        if all(i < len(pose) for i in (hip, knee, ankle, foot)):
            scap(canvas, px(hip),   px(knee),  PANTS,    W_TH)
            scap(canvas, px(knee),  px(ankle), PANTS_SH, W_SH)
            scap(canvas, px(ankle), px(foot),  SHOE,     W_FOOT)

    # Ground shadow under feet (subtle ellipse)
    l_foot = px(31) if 31 < len(pose) else None
    r_foot = px(32) if 32 < len(pose) else None
    if l_foot and r_foot:
        shadow_cx = (l_foot[0] + r_foot[0]) // 2
        shadow_cy = max(l_foot[1], r_foot[1]) + W_FOOT // 2 + 4
        shadow_rx = abs(r_foot[0] - l_foot[0]) // 2 + W_FOOT
        shadow_ry = max(4, shadow_rx // 4)
        overlay = canvas.copy()
        cv2.ellipse(overlay, (shadow_cx, shadow_cy),
                    (shadow_rx, shadow_ry), 0, 0, 360, (190, 188, 185), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)

    # ── 3. Torso ──────────────────────────────────────────────────────────
    torso_pts = [
        (ls[0]   - W_UA,       ls[1]),
        (rs[0]   + W_UA,       rs[1]),
        (rhip[0] + W_TH // 2, rhip[1]),
        (lhip[0] - W_TH // 2, lhip[1]),
    ]
    soft_poly(canvas, torso_pts, SHIRT)

    # ── 4. Upper arms (short sleeve — shirt colour) ───────────────────────
    scap(canvas, ls, px(13), SHIRT_SH, W_UA)
    scap(canvas, rs, px(14), SHIRT_SH, W_UA)

    # ── 5. Forearms (skin) ────────────────────────────────────────────────
    scap(canvas, px(13), px(15), SKIN, W_FA)
    scap(canvas, px(14), px(16), SKIN, W_FA)

    # ── 6. Collar ─────────────────────────────────────────────────────────
    col_cx   = mid_sh[0]
    col_cy   = mid_sh[1]
    col_ry   = max(5, int(head_r * 0.14))
    col_rx   = W_NECK + int(head_r * 0.14)
    # White collar arc (top half of ellipse)
    cv2.ellipse(canvas, (col_cx, col_cy), (col_rx, col_ry),
                0, 180, 360, COLLAR, -1, cv2.LINE_AA)
    # V-shaped opening: draw shirt-coloured triangle in the collar gap
    v_pts = np.array([
        (col_cx - col_rx // 2, col_cy),
        (col_cx,               col_cy + col_ry * 2),
        (col_cx + col_rx // 2, col_cy),
    ], np.int32)
    cv2.fillPoly(canvas, [v_pts], SHIRT)

    # ── 7. Neck ───────────────────────────────────────────────────────────
    scap(canvas, mid_sh, neck_top, SKIN, W_NECK)

    # ── 8. Head circle ────────────────────────────────────────────────────
    cv2.circle(canvas, nose_pt, head_r, SKIN, -1, cv2.LINE_AA)

    # ── 9. Front hair spike (sweeps over forehead) ────────────────────────
    draw_hair_front_spike(canvas, cx, cy, head_r)

    # ── 10. Face features ─────────────────────────────────────────────────
    draw_face(canvas, pose, w, h, head_r, cx, cy)

    # ── 11. Hands ─────────────────────────────────────────────────────────
    draw_hand(canvas, l_hand, w, h)
    draw_hand(canvas, r_hand, w, h)

    return canvas


# ── Main ──────────────────────────────────────────────────────────────────────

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
                    LABEL_FONT, 0.7, (160, 155, 148), 2, cv2.LINE_AA)

        out.write(np.hstack([orig, avatar]))

        if (i + 1) % 30 == 0 or (i + 1) == total:
            print(f"  {i+1}/{total} frames ({(i+1)/total*100:.0f}%)", end="\r")

    orig_cap.release()
    out.release()
    print(f"\nDone → {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
