import cv2
import mediapipe as mp
import os
import time
import csv

from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# AI model location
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

# Start webcam
cap = cv2.VideoCapture(0)

good_seconds = 0
poor_seconds = 0
last_time = time.time()
start_time = time.time()
bad_start = None
warning_seconds = 5
score = 0

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    now = time.time()
    delta = min(now - last_time, 1.0)
    last_time = now

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int((now - start_time) * 1000)
    results = landmarker.detect_for_video(mp_image, timestamp)

    h, w, _ = frame.shape
    status = "NO PERSON DETECTED"

    if results.pose_landmarks:

        points = results.pose_landmarks[0]

        connections = [
            (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28)
        ]

        for a, b in connections:

            p1 = points[a]
            p2 = points[b]

            cv2.line(
                frame,
                (int(p1.x * w), int(p1.y * h)),
                (int(p2.x * w), int(p2.y * h)),
                (0, 255, 0),
                2
            )

        head_x = (points[7].x + points[8].x) / 2
        shoulder_x = (points[11].x + points[12].x) / 2
        hip_x = (points[23].x + points[24].x) / 2

        shoulder_width = abs(points[11].x - points[12].x)

        if shoulder_width > 0.01:

            head_offset = abs(head_x - shoulder_x) / shoulder_width
            body_offset = abs(shoulder_x - hip_x) / shoulder_width
            shoulder_tilt = abs(points[11].y - points[12].y) / shoulder_width

            poor = (
                head_offset > 0.20 or
                body_offset > 0.25 or
                shoulder_tilt > 0.20
            )

            if poor:

                poor_seconds += delta

                if bad_start is None:
                    bad_start = now

                if now - bad_start >= warning_seconds:
                    status = "WARNING: FIX YOUR POSTURE!"
                else:
                    status = "POOR POSTURE"

            else:

                good_seconds += delta
                bad_start = None
                status = "GOOD ALIGNMENT"

        else:
            bad_start = None

    else:
        bad_start = None

    total = good_seconds + poor_seconds

    if total > 0:
        score = (good_seconds / total) * 100
    else:
        score = 0

    cv2.putText(
        frame,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255) if "POOR" in status or "WARNING" in status else (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Good: {int(good_seconds)} sec",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Poor: {int(poor_seconds)} sec",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Posture Score: {score:.1f}%",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.imshow("AI Posture Coach - Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Stop webcam
cap.release()
landmarker.close()
cv2.destroyAllWindows()
# Create session report
report_path = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "posture_report.txt"
)

with open(report_path, "w") as report:

    report.write("AI POSTURE COACH - SESSION REPORT\n")
    report.write(f"Date: {datetime.now()}\n")
    report.write(f"Good posture: {int(good_seconds)} seconds\n")
    report.write(f"Poor posture: {int(poor_seconds)} seconds\n")
    report.write(f"Posture score: {score:.1f}%\n")
history_path = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "posture_history.csv"
)

file_exists = os.path.isfile(history_path)

with open(history_path, "a", newline="") as history_file:
    writer = csv.writer(history_file)

    if not file_exists:
        writer.writerow([
            "Date",
            "Good Posture (seconds)",
            "Poor Posture (seconds)",
            "Posture Score (%)"
        ])

    writer.writerow([
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        int(good_seconds),
        int(poor_seconds),
        round(score, 1)
    ])
print("Session report saved to Desktop!")
print(f"Posture score: {score:.1f}%")