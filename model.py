# Student Performance Prediction System
# Machine Learning Model Training

import pandas as pd
import pickle

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# Project folder path
BASE_DIR = Path(__file__).resolve().parent

# Dataset path
DATASET_PATH = BASE_DIR / "dataset" / "student_data.csv"

# Model save path
MODEL_PATH = BASE_DIR / "student_model.pkl"


# Step 1: Load Dataset
print("\nLoading Student Dataset...")

data = pd.read_csv(DATASET_PATH)

print("\nDataset Loaded Successfully!")

print("\nFirst 5 Records:")
print(data.head())


# Step 2: Separate Input and Output

X = data[
    [
        "study_hours",
        "attendance",
        "previous_score",
        "assignment_score"
    ]
]

y = data["final_marks"]


# Step 3: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Step 4: Create Machine Learning Model

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# Step 5: Train Model

print("\nTraining Machine Learning Model...")

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")


# Step 6: Predict Test Data

predictions = model.predict(X_test)


# Step 7: Evaluate Model

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nModel Evaluation Results")

print("Mean Absolute Error:", round(mae, 2))

print("R2 Score:", round(r2, 2))


# Step 8: Save Trained Model

with open(MODEL_PATH, "wb") as file:

    pickle.dump(model, file)


print("\nModel Saved Successfully!")

print("Saved File:", MODEL_PATH.name)


print("\n--------------------------------")
print("STUDENT PERFORMANCE MODEL READY!")
print("--------------------------------")