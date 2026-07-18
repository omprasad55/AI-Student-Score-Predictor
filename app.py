from flask import Flask, render_template, request
import joblib
import pandas as pd

from explainability import explain_student
from recommendations import generate_recommendations
from gemini_helper import generate_summary, generate_chat_reply

app = Flask(__name__)

# Load trained model
model = joblib.load("models/ridge_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # ---------------- Student Input ---------------- #

    student = {

        "Hours_Studied": float(request.form["Hours_Studied"]),
        "Attendance": float(request.form["Attendance"]),
        "Parental_Involvement": request.form["Parental_Involvement"],
        "Access_to_Resources": request.form["Access_to_Resources"],
        "Extracurricular_Activities": request.form["Extracurricular_Activities"],
        "Sleep_Hours": float(request.form["Sleep_Hours"]),
        "Previous_Scores": float(request.form["Previous_Scores"]),
        "Motivation_Level": request.form["Motivation_Level"],
        "Internet_Access": request.form["Internet_Access"],
        "Tutoring_Sessions": float(request.form["Tutoring_Sessions"]),
        "Family_Income": request.form["Family_Income"],
        "Teacher_Quality": request.form["Teacher_Quality"],
        "School_Type": request.form["School_Type"],
        "Peer_Influence": request.form["Peer_Influence"],
        "Physical_Activity": float(request.form["Physical_Activity"]),
        "Learning_Disabilities": request.form["Learning_Disabilities"],
        "Parental_Education_Level": request.form["Parental_Education_Level"],
        "Distance_from_Home": request.form["Distance_from_Home"],
        "Gender": request.form["Gender"]

    }

    # Convert to DataFrame
    student_df = pd.DataFrame([student])

    # ---------------- Prediction ---------------- #

    prediction = model.predict(student_df)[0]

    # ---------------- Explainability ---------------- #

    strengths, weaknesses = explain_student(student_df)

    # ---------------- Recommendations ---------------- #

    recommendations = generate_recommendations(student_df)

    # ---------------- Gemini AI Summary ---------------- #

    summary = generate_summary(
        round(prediction, 2),
        strengths,
        weaknesses,
        recommendations
    )

    # ---------------- Display ---------------- #

    return render_template(
        "result.html",
        prediction=round(prediction, 2),
        student=student,
        strengths=strengths,
        weaknesses=weaknesses,
        recommendations=recommendations,
        summary=summary
    )



@app.route("/analytics-data")
def analytics_data():
    try:
        df_clean = pd.read_csv("data/processed/cleaned_student_data.csv")
        
        # 1. KPIs
        total = int(len(df_clean))
        avg_score = float(df_clean["Exam_Score"].mean())
        avg_attendance = float(df_clean["Attendance"].mean())
        avg_study = float(df_clean["Hours_Studied"].mean())
        
        # 2. Study Hours vs Avg Score
        df_study = df_clean.copy()
        df_study["Rounded_Study"] = df_study["Hours_Studied"].round().astype(int)
        study_grp = df_study.groupby("Rounded_Study")["Exam_Score"].agg(["mean", "count"])
        study_hours_labels = sorted(list(study_grp.index))
        study_hours_scores = [float(study_grp.loc[h, "mean"]) for h in study_hours_labels]
        
        # 3. Attendance bins vs Avg Score
        att_labels = ['60-65%', '65-70%', '70-75%', '75-80%', '80-85%', '85-90%', '90-95%', '95-100%']
        att_scores = []
        for label in att_labels:
            if label == '95-100%':
                sub = df_clean[df_clean["Attendance"] >= 95]
            elif label == '90-95%':
                sub = df_clean[(df_clean["Attendance"] >= 90) & (df_clean["Attendance"] < 95)]
            elif label == '85-90%':
                sub = df_clean[(df_clean["Attendance"] >= 85) & (df_clean["Attendance"] < 90)]
            elif label == '80-85%':
                sub = df_clean[(df_clean["Attendance"] >= 80) & (df_clean["Attendance"] < 85)]
            elif label == '75-80%':
                sub = df_clean[(df_clean["Attendance"] >= 75) & (df_clean["Attendance"] < 80)]
            elif label == '70-75%':
                sub = df_clean[(df_clean["Attendance"] >= 70) & (df_clean["Attendance"] < 75)]
            elif label == '65-70%':
                sub = df_clean[(df_clean["Attendance"] >= 65) & (df_clean["Attendance"] < 70)]
            else:
                sub = df_clean[(df_clean["Attendance"] >= 60) & (df_clean["Attendance"] < 65)]
            
            val = float(sub["Exam_Score"].mean()) if len(sub) > 0 else 0.0
            att_scores.append(val)
            
        # 4. Previous Scores Distribution (Histogram)
        prev_labels = ['40-45', '45-50', '50-55', '55-60', '60-65', '65-70', '70-75', '75-80', '80-85', '85-90', '90-95', '95-100']
        prev_bins = [0] * 12
        for val in df_clean["Previous_Scores"]:
            idx = int((val - 40) // 5)
            if idx < 0:
                idx = 0
            if idx > 11:
                idx = 11
            prev_bins[idx] += 1
            
        # 5. Insights
        df_study_more = df_clean[df_clean["Hours_Studied"] > 18]
        df_study_less = df_clean[df_clean["Hours_Studied"] <= 18]
        df_att_more = df_clean[df_clean["Attendance"] > 90]
        df_att_less = df_clean[df_clean["Attendance"] <= 90]
        df_tutor_more = df_clean[df_clean["Tutoring_Sessions"] > 2]
        df_tutor_none = df_clean[df_clean["Tutoring_Sessions"] == 0]
        
        insights = {
            "avgStudyMore": float(df_study_more["Exam_Score"].mean()) if len(df_study_more) > 0 else 0.0,
            "avgStudyLess": float(df_study_less["Exam_Score"].mean()) if len(df_study_less) > 0 else 0.0,
            "avgAttMore": float(df_att_more["Exam_Score"].mean()) if len(df_att_more) > 0 else 0.0,
            "avgAttLess": float(df_att_less["Exam_Score"].mean()) if len(df_att_less) > 0 else 0.0,
            "avgTutorMore": float(df_tutor_more["Exam_Score"].mean()) if len(df_tutor_more) > 0 else 0.0,
            "avgTutorNone": float(df_tutor_none["Exam_Score"].mean()) if len(df_tutor_none) > 0 else 0.0
        }
        
        return {
            "total": total,
            "avgScore": avg_score,
            "avgAttendance": avg_attendance,
            "avgStudy": avg_study,
            "studyHours": {
                "labels": study_hours_labels,
                "scores": study_hours_scores
            },
            "attendance": {
                "labels": att_labels,
                "scores": att_scores
            },
            "previousScores": {
                "labels": prev_labels,
                "bins": prev_bins
            },
            "insights": insights
        }
    except Exception as e:
        return {"error": str(e)}, 500


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    message = data.get("message", "")
    prediction = data.get("prediction", "")
    strengths = data.get("strengths", [])
    weaknesses = data.get("weaknesses", [])
    recommendations = data.get("recommendations", [])
    history = data.get("history", [])

    if not message:
        return {"reply": "Please provide a message."}, 400

    reply = generate_chat_reply(
        message=message,
        prediction=prediction,
        strengths=strengths,
        weaknesses=weaknesses,
        recommendations=recommendations,
        history=history
    )

    return {"reply": reply}


if __name__ == "__main__":
    app.run(debug=True)
    