import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load training data
data = pd.read_csv("posture_training_data.csv")

# Features and labels
X = data[
    ["head_offset", "body_offset", "shoulder_tilt"]
]

y = data["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Create AI model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

# Save trained model
joblib.dump(model, "posture_classifier.pkl")

print("AI MODEL TRAINED SUCCESSFULLY!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("Model saved as posture_classifier.pkl")