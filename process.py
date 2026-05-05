import cv2
import json
import os
import sys
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

INPUT_VIDEO = "recorded_video.mp4"
OUTPUT_JSON = "landmarks.json"
MODELS_DIR = "models"

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def ensure_model(filename, url):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        print(f"Downloading {filename}…")
        urllib.request.urlretrieve(url, path)
        print(f"  Saved → {path}")
    return path


def extract_pose(result):
    if not result.pose_landmarks:
        return None
    return [[lm.x, lm.y, lm.z, lm.visibility] for lm in result.pose_landmarks[0]]


def extract_hands(result):
    left_hand = right_hand = None
    for handedness_list, landmarks in zip(result.handedness, result.hand_landmarks):
        label = handedness_list[0].category_name  # "Left" or "Right" from image perspective
        data = [[lm.x, lm.y, lm.z, 1.0] for lm in landmarks]
        # Tasks API labels are mirrored relative to the person; swap to match anatomical sides
        if label == "Left":
            right_hand = data
        else:
            left_hand = data
    return left_hand, right_hand


def main():
    pose_model = ensure_model("pose_landmarker_heavy.task", POSE_MODEL_URL)
    hand_model = ensure_model("hand_landmarker.task", HAND_MODEL_URL)

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Error: cannot open {INPUT_VIDEO}. Run record.py first.")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height}, {fps:.1f} fps, ~{total_frames} frames")
    print("Processing with MediaPipe Tasks API…")

    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=pose_model),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=hand_model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frames_data = []
    pose_count = left_count = right_count = 0

    with (
        vision.PoseLandmarker.create_from_options(pose_options) as pose_det,
        vision.HandLandmarker.create_from_options(hand_options) as hand_det,
    ):
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000 / fps)

            pose_result = pose_det.detect_for_video(mp_image, timestamp_ms)
            hand_result = hand_det.detect_for_video(mp_image, timestamp_ms)

            pose = extract_pose(pose_result)
            left_hand, right_hand = extract_hands(hand_result)

            if pose:
                pose_count += 1
            if left_hand:
                left_count += 1
            if right_hand:
                right_count += 1

            frames_data.append({"pose": pose, "left_hand": left_hand, "right_hand": right_hand})
            frame_idx += 1

            if frame_idx % 30 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
                print(f"  {frame_idx}/{total_frames} frames ({pct:.0f}%)", end="\r")

    cap.release()
    print()

    data = {"fps": fps, "width": width, "height": height, "frames": frames_data}
    with open(OUTPUT_JSON, "w") as f:
        json.dump(data, f)

    n = len(frames_data)
    print(f"Done. {n} frames → {OUTPUT_JSON}")
    print(f"  Pose:        {pose_count}/{n} ({pose_count/n*100:.0f}%)")
    print(f"  Left hand:   {left_count}/{n} ({left_count/n*100:.0f}%)")
    print(f"  Right hand:  {right_count}/{n} ({right_count/n*100:.0f}%)")


if __name__ == "__main__":
    main()
