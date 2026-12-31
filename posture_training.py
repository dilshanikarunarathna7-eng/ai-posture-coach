import cv2
import mediapipe as mp
import csv
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "pose_landmarker_lite.task"
)

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO
)

landmarker = vision.PoseLandmarker.create_from_options(options)

csv_file = "posture_training_data.csv"

cap = cv2.VideoCapture(0)

print("G = Good Posture")
print("P = Poor Posture")
print("Q = Quit")

start_time = time.time()
sample_count = 0

with open(csv_file, "a", newline="") as file:
    writer = csv.writer(file)

    if os.path.getsize(csv_file) == 0:
        writer.writerow([
            "head_offset",
            "body_offset",
            "shoulder_tilt",
            "label"
        ])

    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            break

        now = time.time()
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((now - start_time) * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp)

        label = None

        if results.pose_landmarks:
            points = results.pose_landmarks[0]

            head_x = (points[7].x + points[8].x) / 2
            shoulder_x = (points[11].x + points[12].x) / 2
            hip_x = (points[23].x + points[24].x) / 2

            shoulder_width = abs(points[11].x - points[12].x)

            if shoulder_width > 0.01:
                head_offset = abs(head_x - shoulder_x) / shoulder_width
                body_offset = abs(shoulder_x - hip_x) / shoulder_width
                shoulder_tilt = abs(points[11].y - points[12].y) / shoulder_width

                cv2.putText(
                    frame,
                    "G = GOOD | P = POOR",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("g"):
                    label = "Good"
                elif key == ord("p"):
                    label = "Poor"
                elif key == ord("q"):
                    break

                if label:
                    writer.writerow([
                        head_offset,
                        body_offset,
                        shoulder_tilt,
                        label
                    ])

                    file.flush()
                    sample_count += 1
                    print(f"Saved {label} sample: {sample_count}")

        cv2.imshow("Posture Data Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
landmarker.close()
cv2.destroyAllWindows()

print("Data collection finished!")
print(f"Total samples: {sample_count}")