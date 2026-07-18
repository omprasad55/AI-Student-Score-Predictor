import joblib
import pandas as pd

# Load the saved model
model = joblib.load("models/ridge_model.pkl")

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_student_data.csv")

# Take one student as test input
student = df.drop("Exam_Score", axis=1).iloc[[0]]

# Actual score, only for comparison
actual_score = df["Exam_Score"].iloc[0]

# Predict
predicted_score = model.predict(student)[0]

print("Model loaded successfully!")
print("\nActual Exam Score:", actual_score)
print("Predicted Exam Score:", round(predicted_score, 2))