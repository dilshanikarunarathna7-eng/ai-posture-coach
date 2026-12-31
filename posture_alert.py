import cv2
import mediapipe as mp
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

cap = cv2.VideoCapture(0)

bad_posture_start = None
warning_seconds = 5
start_time = time.time()

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int((time.time() - start_time) * 1000)

    results = landmarker.detect_for_video(mp_image, timestamp)

    h, w, _ = frame.shape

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
                (0, 255, 0), 3
            )

        head_x = (points[7].x + points[8].x) / 2
        shoulder_x = (points[11].x + points[12].x) / 2
        hip_x = (points[23].x + points[24].x) / 2

        shoulder_width = abs(points[11].x - points[12].x)

        if shoulder_width > 0.01:
            head_offset = abs(head_x - shoulder_x) / shoulder_width
            body_offset = abs(shoulder_x - hip_x) / shoulder_width
            shoulder_tilt = abs(points[11].y - points[12].y) / shoulder_width

            poor_posture = (
                head_offset > 0.20 or
                body_offset > 0.25 or
                shoulder_tilt > 0.20
            )

            if poor_posture:
                if bad_posture_start is None:
                    bad_posture_start = time.time()

                elapsed = time.time() - bad_posture_start

                if elapsed >= warning_seconds:
                    status = "WARNING: FIX YOUR POSTURE!"
                    color = (0, 0, 255)
                else:
                    status = "POOR POSTURE"
                    color = (0, 165, 255)

            else:
                bad_posture_start = None
                status = "GOOD ALIGNMENT"
                color = (0, 255, 0)

            cv2.putText(
                frame, status, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, color, 2
            )

    else:
        bad_posture_start = None

        cv2.putText(
            frame, "NO PERSON DETECTED",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

    cv2.imshow("AI Posture Coach", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
landmarker.close()
cv2.destroyAllWindows()