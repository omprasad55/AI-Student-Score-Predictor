import pandas as pd

df = pd.read_csv("data/processed/cleaned_student_data.csv")

# Print numerical column means
numeric_cols = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores", "Tutoring_Sessions", "Physical_Activity"]
for col in numeric_cols:
    print(f"{col}: {df[col].mean():.4f}")

print("\n--- Categorical Proportions ---")
categorical_cols = ["Parental_Involvement", "Access_to_Resources", "Extracurricular_Activities", "Motivation_Level", "Internet_Access", "Family_Income", "Teacher_Quality", "School_Type", "Peer_Influence", "Learning_Disabilities", "Parental_Education_Level", "Distance_from_Home", "Gender"]
for col in categorical_cols:
    print(f"\n{col} proportions:")
    print(df[col].value_counts(normalize=True))
