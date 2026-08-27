# 🎓 Student Performance AI

An Explainable Artificial Intelligence (XAI)-based Student Performance Prediction and Academic Mentorship System developed using Machine Learning, Flask, SHAP, and Google Gemini AI.

The application predicts a student's expected academic performance using multiple academic, behavioural, and socio-economic factors while providing transparent explanations through Explainable AI (XAI). In addition to prediction, the system offers personalized academic insights, identifies strengths and growth opportunities, and provides AI-powered mentorship recommendations.

---

## ✨ Features

- 🎯 Student Performance Prediction
- 🤖 AI Mentor powered by Google Gemini
- 🧠 SHAP-based Local Explainable AI
- 🌍 Global Explainable AI Dashboard
- 📊 Feature Importance Visualization
- 📉 Correlation Heatmap
- 📈 Model Performance Comparison
- 💡 Personalized Academic Recommendations
- 📚 Student Strength & Growth Opportunity Analysis
- 📊 Interactive Dashboard

---

## 🧠 Machine Learning Models

The following regression algorithms were trained and evaluated:

- ⭐ Ridge Regression (Selected Model)
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

### Evaluation Metrics

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

Ridge Regression was selected as the final model based on its predictive performance and interpretability.

---

## 🔍 Explainable AI (XAI)

The project integrates **SHAP (SHapley Additive exPlanations)** to improve model transparency.

### Local Explainability

Provides student-specific explanations including:

- Feature Contributions
- Academic Strengths
- Growth Opportunities
- Personalized Prediction Explanation

### Global Explainability

Provides model-level insights including:

- Feature Importance
- Correlation Analysis
- Dataset Analytics
- Model Comparison
- Performance Metrics

---

## 🛠️ Technology Stack

### Frontend

- HTML5
- CSS3
- Bootstrap 5
- JavaScript
- Chart.js

### Backend

- Python
- Flask

### Machine Learning

- Scikit-learn
- Pandas
- NumPy
- Joblib

### Explainable AI

- SHAP (SHapley Additive exPlanations)

### AI Integration

- Google Gemini API

---

## 📂 Dataset

**Dataset:** Student Performance Factors Dataset

**Total Records:** 6,607 Students

**Target Variable:**

- Exam Score

The dataset contains multiple academic and personal factors including:

- Attendance
- Hours Studied
- Previous Scores
- Tutoring Sessions
- Sleep Hours
- Motivation Level
- Physical Activity
- Peer Influence
- Parental Involvement
- Internet Access
- Access to Resources
- Family Income
- Extracurricular Activities
- Learning Disabilities

---

## 📸 Project Screenshots

### Home Page

![Home](screenshots/home1.png)

---

### Prediction Dashboard

![Prediction Dashboard](screenshots/home2.png)

---

### Local Explainable AI

![Local XAI](screenshots/local1.png)

![Local XAI](screenshots/local2.png)

---

### Global Explainable AI

![Global Dashboard](screenshots/global1.png)

![Model Analytics](screenshots/global2.png)

![Feature Importance](screenshots/global3.png)

---

### AI Mentor

![AI Mentor](screenshots/ai.png)

---

## 📁 Project Structure

```text
Student-Performance-AI/
│
├── app.py
├── explainability.py
├── recommendations.py
├── gemini_helper.py
├── README.md
├── requirements.txt
├── .gitignore
├── .env
│
├── data/
├── models/
├── notebooks/
├── screenshots/
├── static/
└── templates/
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/sanskriti8505/student-performance-ai
```

Move into the project directory

```bash
cd student-performance-ai
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

Run the application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## 🚀 Future Enhancements

- Student Authentication System
- Historical Performance Tracking
- PDF Report Generation
- Cloud Deployment
- Mobile Application
- Deep Learning-based Prediction Models
- Personalized Learning Roadmaps

---

## 👩‍💻 Author

**Sanskriti Sharma**
Lovely Professional University, Phagwara, Punjab
B.Tech Computer Science Engineering (Artificial Intelligence & Machine Learning)

---

## 📜 License

This project is licensed under the MIT License.