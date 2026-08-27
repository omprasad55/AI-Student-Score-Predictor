def generate_recommendations(student):
    recommendations_list = []

    # Extract clean student variables
    attendance = float(student["Attendance"].iloc[0])
    study_hours = float(student["Hours_Studied"].iloc[0])
    sleep = float(student["Sleep_Hours"].iloc[0])
    tutoring = float(student["Tutoring_Sessions"].iloc[0])
    previous_score = float(student["Previous_Scores"].iloc[0])
    motivation = str(student["Motivation_Level"].iloc[0])
    peer_influence = str(student["Peer_Influence"].iloc[0])
    resources = str(student["Access_to_Resources"].iloc[0])
    parental_involvement = str(student["Parental_Involvement"].iloc[0])
    physical_activity = float(student["Physical_Activity"].iloc[0])
    teacher_quality = str(student["Teacher_Quality"].iloc[0])
    internet = str(student["Internet_Access"].iloc[0])
    extracurricular = str(student["Extracurricular_Activities"].iloc[0])

    # Check for Strong Profile State (exactly matches explainability.py)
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

    if is_excellent_profile:
        return []

    # Check Attendance Gaps
    if attendance < 90:
        recommendations_list.append({
            "priority": 1,
            "text": "Increase attendance above 95%."
        })
    elif attendance < 95:
        recommendations_list.append({
            "priority": 2,
            "text": "Increase attendance above 95%."
        })

    # Check Study Hours Gaps
    if study_hours < 20:
        recommendations_list.append({
            "priority": 1,
            "text": "Increase study hours to 30+ hrs/week."
        })
    elif study_hours < 30:
        recommendations_list.append({
            "priority": 2,
            "text": "Increase study hours to 30+ hrs/week."
        })

    # Check Previous Score Gaps
    if previous_score < 80:
        recommendations_list.append({
            "priority": 1,
            "text": "Strengthen academic foundation."
        })
    elif previous_score < 90:
        recommendations_list.append({
            "priority": 2,
            "text": "Strengthen academic foundation."
        })

    # Check Tutoring Gaps
    if tutoring <= 2:
        recommendations_list.append({
            "priority": 2,
            "text": "Attend tutoring sessions regularly."
        })
    elif tutoring < 6:
        recommendations_list.append({
            "priority": 3,
            "text": "Attend tutoring sessions regularly."
        })

    # Check Sleep Gaps
    if sleep < 7 or sleep > 9:
        recommendations_list.append({
            "priority": 2,
            "text": "Improve sleep routine."
        })

    # Check Motivation Gaps
    if motivation == 'Low':
        recommendations_list.append({
            "priority": 1,
            "text": "Build learning motivation."
        })
    elif motivation == 'Medium':
        recommendations_list.append({
            "priority": 2,
            "text": "Build learning motivation."
        })

    # Check Resources Gaps
    if resources == 'Low':
        recommendations_list.append({
            "priority": 1,
            "text": "Improve learning resources."
        })

    # Check Peer Gaps
    if peer_influence == 'Negative':
        recommendations_list.append({
            "priority": 2,
            "text": "Build a positive learning environment."
        })

    # Check Parental Gaps
    if parental_involvement == 'Low':
        recommendations_list.append({
            "priority": 2,
            "text": "Increase learning support at home."
        })

    # Check Physical Activity Gaps
    if physical_activity < 2:
        recommendations_list.append({
            "priority": 3,
            "text": "Increase physical activity."
        })
    elif physical_activity < 5:
        recommendations_list.append({
            "priority": 3,
            "text": "Increase physical activity."
        })

    # Check Teacher Quality Gaps
    if teacher_quality == 'Low':
        recommendations_list.append({
            "priority": 3,
            "text": "Utilize supplementary study materials."
        })

    # Check Internet Gaps
    if internet == 'No':
        recommendations_list.append({
            "priority": 3,
            "text": "Improve internet availability."
        })

    # Check Extracurricular Gaps
    if extracurricular == 'No':
        recommendations_list.append({
            "priority": 3,
            "text": "Participate in extracurricular activities."
        })

    # Sort by priority rank (1 first, then 2, then 3)
    sorted_recommendations = sorted(recommendations_list, key=lambda x: x["priority"])
    final_recommendations = [item["text"] for item in sorted_recommendations[:3]]

    return final_recommendations