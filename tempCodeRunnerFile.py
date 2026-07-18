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
        strengths=strengths,
        weaknesses=weaknesses,
        recommendations=recommendations,
        summary=summary
    )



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
    