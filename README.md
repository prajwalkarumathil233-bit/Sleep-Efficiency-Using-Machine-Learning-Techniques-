# Sleep Efficiency Using Machine Learning Techniques

A machine learning web application that predicts a person's sleep efficiency score based on lifestyle and physiological data.

## About the Project

This project uses a **Random Forest** machine learning model to predict sleep efficiency based on inputs such as age, sleep duration, caffeine intake, exercise frequency, and more. Built with Python, Scikit-learn, Pandas, and NumPy for the ML pipeline, and deployed via a **Flask web application** for real-time user predictions.

The system also uses **SHAP (SHapley Additive exPlanations)** to explain which factors are most affecting a user's sleep efficiency — making it not just a prediction tool, but an awareness tool.

---

## Features

- Predicts sleep efficiency as a percentage
- Explains which lifestyle factors are impacting sleep quality
- REST API built with Flask
- SHAP-based feature importance for personalized insights
- Supports User, Doctor, and Admin roles

---

## Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3.8+ |
| ML Library | Scikit-learn, SHAP |
| Data Processing | Pandas, NumPy |
| Web Framework | Flask, Flask-CORS |
| Model Storage | Joblib |
| Frontend | HTML, CSS, Bootstrap |

---

## Input Features

| Feature | Type | Description |
|---|---|---|
| Age | int | User's age |
| Gender | male/female | User's gender |
| Sleep duration | float | Hours of sleep |
| REM sleep percentage | float | % of REM sleep |
| Deep sleep percentage | float | % of deep sleep |
| Light sleep percentage | float | % of light sleep |
| Awakenings | int | Number of times woken up |
| Caffeine consumption | float | mg of caffeine consumed |
| Alcohol consumption | float | Units of alcohol |
| Smoking status | yes/no | Whether the user smokes |
| Exercise frequency | int | Days per week of exercise |
| Bedtime | datetime | Time the user went to bed |
| Wakeup time | datetime | Time the user woke up |

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Health check |
| `/predict` | POST | Get sleep efficiency prediction |
| `/features` | GET | List all model input features |
| `/docs` | GET | API documentation |

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/prajwalkarumathil233-bit/Sleep-Efficiency-Using-Machine-Learning-Techniques-.git

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Flask app
python app.py
```

Then open your browser and go to: `http://localhost:5000`

---

## Project By

**Prajwal K**  
MCA Graduate — Krupanidhi College of Management, Bengaluru  
Under the guidance of Ms. Jissy Thomas, Assistant Professor  
Bengaluru North University — 2024-25
