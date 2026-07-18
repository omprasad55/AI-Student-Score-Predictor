import joblib
import pandas as pd
import shap

# ==============================
# LOAD MODEL
# ==============================
model = joblib.load("models/ridge_model.pkl")
preprocessor = model.named_steps["preprocessor"]
ridge_model = model.named_steps["model"]

# ==============================
# LOAD DATASET (Background for SHAP)
# ==============================
df = pd.read_csv("data/processed/cleaned_student_data.csv")
X = df.drop("Exam_Score", axis=1)
X_transformed = preprocessor.transform(X)
feature_names = preprocessor.get_feature_names_out()

explainer = shap.LinearExplainer(
    ridge_model,
    X_transformed
)

# ==============================
# DISPLAY FORMATTERS
# ==============================
def get_feature_display_text(key, val, is_positive):
    title = ''
    reason = ''
    
    if key == 'Attendance':
        if is_positive:
            title = f"High Attendance ({val}%)" if val >= 95 else f"Good Attendance ({val}%)"
            reason = f"High attendance of {val}% positively influenced the prediction."
        else:
            title = f"Low Attendance ({val}%)"
            reason = f"Attendance is at {val}%, which negatively affected the prediction."
    elif key == 'Hours_Studied':
        if is_positive:
            title = f"Strong Study Habits ({val} hrs/week)" if val >= 30 else f"Consistent Study Hours ({val} hrs/week)"
            reason = f"Studying {val} hours per week improved the predicted score."
        else:
            title = f"Limited Study Hours ({val} hrs/week)"
            reason = f"Weekly study hours ({val} hrs) are low, reducing the predicted score."
    elif key == 'Previous_Scores':
        if is_positive:
            title = f"Strong Previous Academic Performance ({val})" if val >= 90 else f"Solid Previous Performance ({val})"
            reason = f"A strong baseline previous score of {val} supported the prediction."
        else:
            title = f"Lower Previous Academic Performance ({val})"
            reason = f"A lower baseline previous score of {val} reduced the prediction."
    elif key == 'Sleep_Hours':
        if is_positive:
            title = f"Healthy Sleep Habits ({val} hours)"
            reason = f"Adequate daily sleep ({val} hours) supported physical and cognitive wellness."
        else:
            title = f"Insufficient Sleep Hours ({val} hours)"
            reason = f"Daily sleep of {val} hours is low, which may reduce academic focus."
    elif key == 'Tutoring_Sessions':
        if is_positive:
            title = f"Active Tutoring Support ({val} sessions)"
            reason = f"Attending {val} tutoring sessions monthly contributed positively to learning."
        else:
            title = f"Lack of Tutoring Support ({val} sessions)"
            reason = f"Only {val} tutoring sessions attended, indicating limited external study support."
    elif key == 'Physical_Activity':
        if is_positive:
            title = f"Regular Physical Activity ({val} hrs/week)"
            reason = f"Engaging in {val} hours of weekly activity supported healthy cognitive focus."
        else:
            title = f"Low Physical Activity ({val} hrs/week)"
            reason = f"Only {val} hours of physical activity weekly, which may reduce energy levels."
    elif key == 'Parental_Involvement':
        title = f"{val} Parental Involvement"
        reason = f"{val} parental involvement supported academic performance." if val in ['High', 'Medium'] else "Low parental involvement negatively influenced academic performance."
    elif key == 'Access_to_Resources':
        title = f"{val} Access to Resources"
        reason = "Good access to resources supported better academic performance." if val in ['High', 'Medium'] else "Low access to resources negatively influenced performance."
    elif key == 'Motivation_Level':
        title = f"{val} Motivation Level"
        reason = f"{val} motivation levels helped support predicted score." if val in ['High', 'Medium'] else "Low motivation reduced the predicted performance."
    elif key == 'Peer_Influence':
        title = f"{val} Peer Influence"
        reason = f"Peers having a {val.lower()} influence supported academic performance." if val in ['Positive', 'Neutral'] else "Negative peer influence affected academic performance."
    elif key == 'Teacher_Quality':
        title = f"{val} Teacher Quality"
        reason = f"School teacher quality is rated as {val.lower()}, affecting prediction."
    elif key == 'Internet_Access':
        title = "Reliable Internet Access" if val == 'Yes' else "No Internet Access"
        reason = "Internet access at home supported research and study." if val == 'Yes' else "Lack of internet access at home restricted study resources."
    elif key == 'Extracurricular_Activities':
        title = "Active Extracurricular Participation" if val == 'Yes' else "No Extracurricular Activities"
        reason = "Participation in activities supported well-rounded development." if val == 'Yes' else "Lack of extracurricular activities may limit peer integration."
    elif key == 'Learning_Disabilities':
        title = "Learning Disability Present" if val == 'Yes' else "No Learning Disabilities"
        reason = "Learning challenges present, needing additional support." if val == 'Yes' else "No learning disabilities detected."
    elif key == 'Family_Income':
        title = f"{val} Family Income"
        reason = f"Family income level is {val.lower()}, affecting resources."
    else:
        title = f"{key}: {val}"
        reason = "This feature positively influenced performance." if is_positive else "This feature negatively influenced performance."
        
    return title, reason

# ==============================
# EXPLAIN STUDENT
# ==============================
def explain_student(student_df):
    student_transformed = preprocessor.transform(student_df)
    shap_values = explainer(student_transformed)
    shap_array = shap_values.values[0]
    
    # Map raw features back to clean values and contributions
    contributions = {}
    
    # 1. Numeric features
    numeric_features = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores", "Tutoring_Sessions", "Physical_Activity"]
    for f in numeric_features:
        raw_name = next((r for r in feature_names if f in r), None)
        if raw_name:
            idx = list(feature_names).index(raw_name)
            val = student_df[f].iloc[0]
            contributions[f] = {
                "value": val,
                "contribution": shap_array[idx]
            }
            
    # 2. Categorical features
    categorical_features = [
        "Parental_Involvement", "Access_to_Resources", "Extracurricular_Activities",
        "Internet_Access", "Motivation_Level", "Family_Income", "Teacher_Quality",
        "School_Type", "Peer_Influence", "Learning_Disabilities", 
        "Parental_Education_Level", "Distance_from_Home", "Gender"
    ]
    for f in categorical_features:
        val = student_df[f].iloc[0]
        raw_name = None
        for r in feature_names:
            if f in r:
                r_clean = r.replace("cat__", "").replace(f + "_", "").replace(f + " ", "")
                if r_clean == str(val):
                    raw_name = r
                    break
        if raw_name:
            idx = list(feature_names).index(raw_name)
            contributions[f] = {
                "value": val,
                "contribution": shap_array[idx]
            }

    # Extract clean student variables
    attendance = float(student_df["Attendance"].iloc[0])
    study_hours = float(student_df["Hours_Studied"].iloc[0])
    sleep = float(student_df["Sleep_Hours"].iloc[0])
    tutoring = float(student_df["Tutoring_Sessions"].iloc[0])
    previous_score = float(student_df["Previous_Scores"].iloc[0])
    motivation = str(student_df["Motivation_Level"].iloc[0])
    peer_influence = str(student_df["Peer_Influence"].iloc[0])
    resources = str(student_df["Access_to_Resources"].iloc[0])
    parental_involvement = str(student_df["Parental_Involvement"].iloc[0])
    physical_activity = float(student_df["Physical_Activity"].iloc[0])
    teacher_quality = str(student_df["Teacher_Quality"].iloc[0])
    internet = str(student_df["Internet_Access"].iloc[0])
    extracurricular = str(student_df["Extracurricular_Activities"].iloc[0])

    # Check for Strong Profile State
    is_excellent_profile = (
        attendance >= 97 and
        study_hours >= 30 and
        (7 <= sleep <= 9) and
        tutoring >= 6 and
        previous_score >= 90 and
        motivation == 'High' and
        peer_influence == 'Positive' and
        resources == 'High' and
        parental_involvement in ['High', 'Medium']
    )

    strengths_candidates = []
    weaknesses_candidates = []

    # 1. Strengths Analysis
    if attendance >= 95:
        strengths_candidates.append({
            "key": "Attendance", 
            "title": "High Attendance", 
            "reason": f"Maintaining {attendance}% attendance supported consistent academic performance.", 
            "contribution": contributions["Attendance"]["contribution"]
        })
    if study_hours >= 30:
        strengths_candidates.append({
            "key": "Hours_Studied", 
            "title": "Consistent Study Routine", 
            "reason": f"Devoting {study_hours} hours each week to study supported continuous concept mastery.", 
            "contribution": contributions["Hours_Studied"]["contribution"]
        })
    if 7 <= sleep <= 9:
        strengths_candidates.append({
            "key": "Sleep_Hours", 
            "title": "Healthy Sleep Routine", 
            "reason": f"A consistent sleep routine of {sleep} hours supported cognitive focus.", 
            "contribution": contributions["Sleep_Hours"]["contribution"]
        })
    if tutoring >= 6:
        strengths_candidates.append({
            "key": "Tutoring_Sessions", 
            "title": "Consistent Tutoring Support", 
            "reason": f"Attending {tutoring} tutoring sessions each month reinforced subject understanding.", 
            "contribution": contributions["Tutoring_Sessions"]["contribution"]
        })
    if previous_score >= 90:
        strengths_candidates.append({
            "key": "Previous_Scores", 
            "title": "Strong Academic Foundation", 
            "reason": "Previous academic performance provided a solid learning base.", 
            "contribution": contributions["Previous_Scores"]["contribution"]
        })
    if motivation == 'High':
        strengths_candidates.append({
            "key": "Motivation_Level", 
            "title": "Strong Learning Motivation", 
            "reason": "A positive attitude toward learning supported better outcomes.", 
            "contribution": contributions["Motivation_Level"]["contribution"]
        })
    if peer_influence in ['Positive', 'Neutral']:
        strengths_candidates.append({
            "key": "Peer_Influence", 
            "title": "Positive Peer Influence", 
            "reason": "Supportive classmates helped maintain productive study habits.", 
            "contribution": contributions["Peer_Influence"]["contribution"]
        })
    if resources in ['High', 'Medium']:
        strengths_candidates.append({
            "key": "Access_to_Resources", 
            "title": "Good Learning Resources", 
            "reason": "Access to learning tools and resources supported focus and study goals.", 
            "contribution": contributions["Access_to_Resources"]["contribution"]
        })
    if parental_involvement in ['High', 'Medium']:
        strengths_candidates.append({
            "key": "Parental_Involvement", 
            "title": "Active Parental Involvement", 
            "reason": "Parental support at home fostered positive academic discipline.", 
            "contribution": contributions["Parental_Involvement"]["contribution"]
        })
    if physical_activity >= 5:
        strengths_candidates.append({
            "key": "Physical_Activity", 
            "title": "Regular Physical Activity", 
            "reason": f"{physical_activity} hours of weekly exercise contributed to better concentration.", 
            "contribution": contributions["Physical_Activity"]["contribution"]
        })
    if internet == 'Yes':
        strengths_candidates.append({
            "key": "Internet_Access", 
            "title": "Internet Access", 
            "reason": "Having internet access supported research and study.", 
            "contribution": contributions["Internet_Access"]["contribution"]
        })
    if extracurricular == 'Yes':
        strengths_candidates.append({
            "key": "Extracurriculars", 
            "title": "Extracurricular Participation", 
            "reason": "Participating in school activities supported balanced development.", 
            "contribution": contributions["Extracurricular_Activities"]["contribution"]
        })

    # Sort Strengths by model contribution (highest first)
    sorted_strengths = sorted(strengths_candidates, key=lambda x: x["contribution"], reverse=True)
    final_strengths = sorted_strengths[:3]

    # 2. Performance Gaps / Weaknesses Analysis
    if not is_excellent_profile:
        # Check Attendance Gaps
        if attendance < 95:
            weaknesses_candidates.append({
                "key": "Attendance", "priority": 1 if attendance < 90 else 2,
                "title": "Attendance Can Be Improved",
                "reason": "Improving classroom attendance consistency can further enhance overall academic performance."
            })

        # Check Study Hours Gaps
        if study_hours < 30:
            weaknesses_candidates.append({
                "key": "Hours_Studied", "priority": 1 if study_hours < 20 else 2,
                "title": "Increase Weekly Study Hours",
                "reason": "Adding a few more focused study hours each week could improve future performance."
            })

        # Check Tutoring Gaps
        if tutoring < 6:
            weaknesses_candidates.append({
                "key": "Tutoring_Sessions", "priority": 2 if tutoring <= 2 else 3,
                "title": "Consistent Tutoring Support",
                "reason": "Leveraging regular tutoring sessions can help clarify difficult topics and build academic confidence."
            })

        # Check Previous Score Gaps
        if previous_score < 90:
            weaknesses_candidates.append({
                "key": "Previous_Scores", "priority": 1 if previous_score < 80 else 2,
                "title": "Strengthen Academic Foundation",
                "reason": "Revisiting core concepts can help improve future academic outcomes."
            })

        # Check Sleep Gaps
        if sleep < 7 or sleep > 9:
            weaknesses_candidates.append({
                "key": "Sleep_Hours", "priority": 2,
                "title": "Improve Sleep Routine",
                "reason": "Maintaining a more consistent sleep schedule may improve concentration and learning efficiency."
            })

        # Check Motivation Gaps
        if motivation == 'Low' or motivation == 'Medium':
            weaknesses_candidates.append({
                "key": "Motivation_Level", "priority": 1 if motivation == 'Low' else 2,
                "title": "Build Learning Motivation",
                "reason": "Setting regular study goals can improve consistency and engagement."
            })

        # Check Resources Gaps
        if resources == 'Low':
            weaknesses_candidates.append({
                "key": "Access_to_Resources", "priority": 1,
                "title": "Improve Learning Resources",
                "reason": "Using additional learning materials can strengthen understanding."
            })

        # Check Peer Gaps
        if peer_influence == 'Negative':
            weaknesses_candidates.append({
                "key": "Peer_Influence", "priority": 2,
                "title": "Build a Positive Learning Environment",
                "reason": "Collaborating with supportive peers can improve study effectiveness."
            })

        # Check Parental Gaps
        if parental_involvement == 'Low':
            weaknesses_candidates.append({
                "key": "Parental_Involvement", "priority": 2,
                "title": "Increase Learning Support at Home",
                "reason": "Active parental involvement can foster study discipline and support daily progress."
            })

        # Check Physical Activity Gaps
        if physical_activity < 5:
            weaknesses_candidates.append({
                "key": "Physical_Activity", "priority": 3,
                "title": "Increase Physical Activity",
                "reason": "Regular physical exercise can help boost concentration and daily energy levels."
            })

        # Check Teacher Quality Gaps
        if teacher_quality == 'Low':
            weaknesses_candidates.append({
                "key": "Teacher_Quality", "priority": 3,
                "title": "Supplementary Learning Tools",
                "reason": "Utilizing supplementary online tools can help address classroom learning gaps."
            })

        # Check Internet Gaps
        if internet == 'No':
            weaknesses_candidates.append({
                "key": "Internet_Access", "priority": 3,
                "title": "Improve Internet Availability",
                "reason": "Improving internet access ensures continuous availability of online study resources."
            })

        # Check Extracurricular Gaps
        if extracurricular == 'No':
            weaknesses_candidates.append({
                "key": "Extracurricular_Activities", "priority": 3,
                "title": "Participate in Extracurricular Activities",
                "reason": "Balanced extracurricular involvement can support overall personal development."
            })

    # Sort weaknesses by priority rank (1 first, then 2, then 3)
    sorted_weaknesses = sorted(weaknesses_candidates, key=lambda x: x["priority"])
    final_weaknesses = sorted_weaknesses[:3]

    return final_strengths, final_weaknesses