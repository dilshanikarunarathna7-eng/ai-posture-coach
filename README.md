# AI Posture Coach

An AI-powered real-time posture monitoring system using computer vision and machine learning.

## Project Description

AI Posture Coach monitors a user's sitting posture through a webcam and identifies whether the posture is Good or Poor.

## Key Features

- Real-time posture monitoring using a webcam.
- Pose detection using MediaPipe.
- Machine learning classification using Random Forest.
- Five-second startup calibration.
- Poor posture warning after maintaining poor posture for five seconds.
- Posture score tracking.
- Good and poor posture time tracking.
- Dashboard with progress graph and session history.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- Scikit-learn
- Random Forest
- Pandas
- Joblib
- Tkinter

## Installation

Install the required Python libraries:

pip install opencv-python mediapipe scikit-learn pandas joblib
## How to Run

Run the dashboard:

python posture_gui.py
## Project Files

- posture_gui.py – Main dashboard.
- posture_tracking_ai.py – AI posture monitoring.
- posture_classifier.pkl – Trained Random Forest model.
- posture_training_data.csv – Training dataset.
- train_posture_model.py – Model training script.
- pose_landmarker_lite.task – Pose detection model.
- Other Python files – Supporting project modules.

## Calibration Note

The system performs a five-second startup calibration to collect baseline posture measurements. The current classifier uses raw posture features for prediction.

## Author

Dilshani Maduranshani

RYSERA AI Explorer – Final Project
