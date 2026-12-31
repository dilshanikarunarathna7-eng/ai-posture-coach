import cv2
import mediapipe as mp
import os
import time
import joblib
import pandas as pd

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------
# LOAD AI CLASSIFIER
# --------------------------------

folder_path = os.path.dirname(__file__)

classifier_path = os.path.join(
    folder_path,
    "posture_classifier.pkl"
)

posture_model = joblib.load(classifier_path)

print("AI Posture Classifier Loaded!")


# --------------------------------
# LOAD MEDIAPIPE MODEL
# --------------------------------

pose_path = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "pose_landmarker_lite.task"
)

base_options = python.BaseOptions(
    model_asset_path=pose_path
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO
)

landmarker = vision.PoseLandmarker.create_from_options(
    options
)


# --------------------------------
# START CAMERA
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened!")
    landmarker.close()
    raise SystemExit

print("Camera Starting...")
print("Press Q to stop monitoring.")


# --------------------------------
# POSTURE VARIABLES
# --------------------------------

good_seconds = 0
poor_seconds = 0

poor_start = None
warning_seconds = 5

# CALIBRATION
calibration_duration = 5
calibration_samples = []
calibration_start = None
calibrated = False

baseline_head = 0
baseline_body = 0
baseline_tilt = 0

status = "NO PERSON DETECTED"
score = 0

start_time = time.time()
previous_time = start_time


# --------------------------------
# MAIN MONITORING LOOP
# --------------------------------

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Camera reading failed!")
            break

        now = time.time()

        delta = min(now - previous_time, 1.0)
        previous_time = now

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (now - start_time) * 1000
        )

        results = landmarker.detect_for_video(
            mp_image,
            timestamp
        )


        # --------------------------------
        # DETECT PERSON
        # --------------------------------

        if results.pose_landmarks:

            points = results.pose_landmarks[0]

            head_x = (
                points[7].x + points[8].x
            ) / 2

            shoulder_x = (
                points[11].x + points[12].x
            ) / 2

            hip_x = (
                points[23].x + points[24].x
            ) / 2

            shoulder_width = abs(
                points[11].x - points[12].x
            )


            if shoulder_width > 0.01:

                head_offset = (
                    abs(head_x - shoulder_x)
                    / shoulder_width
                )

                body_offset = (
                    abs(shoulder_x - hip_x)
                    / shoulder_width
                )

                shoulder_tilt = (
                    abs(
                        points[11].y - points[12].y
                    ) / shoulder_width
                )


                # --------------------------------
                # CALIBRATION
                # --------------------------------

                if not calibrated:

                    if calibration_start is None:
                        calibration_start = now

                    calibration_samples.append([
                        head_offset,
                        body_offset,
                        shoulder_tilt
                    ])

                    status = "CALIBRATING... SIT STRAIGHT"
                    if (
                        now - calibration_start >= calibration_duration
                        and len(calibration_samples) >= 10
                    ):

                        baseline_head = sum(
                            s[0] for s in calibration_samples
                        ) / len(calibration_samples)

                        baseline_body = sum(
                            s[1] for s in calibration_samples
                        ) / len(calibration_samples)

                        baseline_tilt = sum(
                            s[2] for s in calibration_samples
                        ) / len(calibration_samples)

                        calibrated = True

                        print("Calibration Completed!")

                        print(
                            "Baseline Head:",
                            baseline_head
                        )

                        print(
                            "Baseline Body:",
                            baseline_body
                        )

                        print(
                            "Baseline Shoulder Tilt:",
                            baseline_tilt
                        )

                        status = "CALIBRATION COMPLETE"


                # --------------------------------
                # AI PREDICTION
                # --------------------------------

                else:

                    features = pd.DataFrame(
                        [[
                            head_offset,
                            body_offset,
                            shoulder_tilt
                        ]],
                        columns=[
                            "head_offset",
                            "body_offset",
                            "shoulder_tilt"
                        ]
                    )

                    prediction = posture_model.predict(
                        features
                    )[0]

                    poor = prediction == "Poor"


                    # --------------------------------
                    # POSTURE TRACKING
                    # --------------------------------

                    if poor:

                        poor_seconds += delta

                        if poor_start is None:
                            poor_start = now

                        if now - poor_start >= warning_seconds:

                            status = "WARNING: FIX YOUR POSTURE!"

                        else:

                            status = "POOR POSTURE"

                    else:

                        good_seconds += delta

                        poor_start = None

                        status = "GOOD ALIGNMENT"


            else:

                poor_start = None
                status = "BODY NOT CLEAR"


        else:

            poor_start = None

            if not calibrated:
                status = "NO PERSON - CALIBRATION WAITING"
            else:
                status = "NO PERSON DETECTED"


        # --------------------------------
        # CALCULATE POSTURE SCORE
        # --------------------------------

        total = good_seconds + poor_seconds

        if total > 0:

            score = (
                good_seconds / total
            ) * 100


        # --------------------------------
        # DISPLAY STATUS
        # --------------------------------

        if "WARNING" in status:

            status_color = (0, 0, 255)

        elif "POOR" in status:

            status_color = (0, 165, 255)

        elif "GOOD" in status:

            status_color = (0, 255, 0)

        else:

            status_color = (255, 255, 255)


        cv2.putText(
            frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )


        # --------------------------------
        # DISPLAY TIME AND SCORE
        # --------------------------------
        cv2.putText(
            frame,
            f"Good Time: {good_seconds:.1f}s",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Poor Time: {poor_seconds:.1f}s",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Posture Score: {score:.1f}%",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )


        # --------------------------------
        # SHOW CAMERA WINDOW
        # --------------------------------

        cv2.imshow(
            "AI Posture Coach",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# --------------------------------
# CLEANUP
# --------------------------------

finally:

    cap.release()

    landmarker.close()

    cv2.destroyAllWindows()

    print("\nMonitoring Stopped!")

    print(
        f"Good Posture Time: {good_seconds:.1f} seconds"
    )

    print(
        f"Poor Posture Time: {poor_seconds:.1f} seconds"
    )

    print(
        f"Final Posture Score: {score:.1f}%"
    )