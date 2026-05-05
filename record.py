import cv2
import sys

OUTPUT_FILE = "recorded_video.mp4"


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam.")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = None
    recording = False

    print(f"Camera: {width}x{height} @ {fps:.1f} fps")
    print("Controls: [r] start recording  [s] stop & save  [q] quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: failed to read frame.")
            break

        display = frame.copy()

        if recording:
            out.write(frame)
            cv2.circle(display, (25, 25), 12, (0, 0, 220), -1)
            cv2.putText(display, "REC  press 's' to stop",
                        (45, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)
        else:
            cv2.putText(display, "press 'r' to record  |  'q' to quit",
                        (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Webcam Recorder", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("r") and not recording:
            out = cv2.VideoWriter(OUTPUT_FILE, fourcc, fps, (width, height))
            recording = True
            print("Recording started…")

        elif key == ord("s") and recording:
            recording = False
            out.release()
            out = None
            print(f"Saved → {OUTPUT_FILE}")
            break

        elif key == ord("q"):
            if recording and out:
                out.release()
            print("Quit without saving." if not recording else f"Quit — partial recording saved to {OUTPUT_FILE}.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
