import cv2, csv, time, os
import mediapipe as mp
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from mediapipe.tasks import python as mp_python

RECORD_SECONDS = 10
OUTPUT_CSV = os.path.join("data", "raw_data.csv")
LANDMARK_IDX = 8

def record_tremor():
    os.makedirs("data", exist_ok=True)

    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        print("[ERROR] hand_landmarker.task not found.")
        return

    detected_landmarks = []

    def result_callback(result, output_image, timestamp_ms):
        detected_landmarks.clear()
        if result.hand_landmarks:
            detected_landmarks.extend([(lm.x, lm.y) for lm in result.hand_landmarks[0]])

    options = HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=result_callback,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        print("        Go to System Settings > Privacy > Camera > enable Terminal")
        return

    rows = []
    recording = False
    start_ts = None
    frame_ts = 0
    last_print = -1

    print("\n========================================")
    print("  Parkinson Tremor Recorder (M1 Safe)")
    print("========================================")
    print(f"[INFO] Show your hand to the camera.")
    print(f"[INFO] Recording starts automatically for {RECORD_SECONDS} seconds.")
    print(f"[INFO] Press Ctrl+C to stop early.\n")

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_ts += 33

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            landmarker.detect_async(mp_image, frame_ts)

            if detected_landmarks:
                tip_x, tip_y = detected_landmarks[LANDMARK_IDX]

                if not recording:
                    recording = True
                    start_ts = time.time()
                    print("[OK] Hand detected! Recording started...\n")

                elapsed = time.time() - start_ts
                rows.append({"timestamp": elapsed, "x": tip_x, "y": tip_y})

                sec = int(elapsed)
                if sec != last_print:
                    last_print = sec
                    bar = "#" * (sec + 1)
                    print(f"  [{bar:<10}] {elapsed:.1f}s / {RECORD_SECONDS}s  x={tip_x:.3f} y={tip_y:.3f}")

                if elapsed >= RECORD_SECONDS:
                    print("\n[OK] Recording complete!")
                    break
            else:
                if not recording:
                    print("[WAIT] No hand detected... show your hand     ", end="\r")

    cap.release()

    if not rows:
        print("\n[WARN] No data collected.")
        return

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "x", "y"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[OK] Saved {len(rows)} frames -> {OUTPUT_CSV}")
    print("[NEXT] Now run: python module2_feature_extraction.py")

if __name__ == "__main__":
    try:
        record_tremor()
    except KeyboardInterrupt:
        print("\n[INFO] Stopped early by user.")
