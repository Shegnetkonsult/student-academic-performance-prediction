# Data-Driven Insights for Student Success
## Predicting Academic Achievement Using Machine Learning

### Case Study: Federal College of Wildlife Management (FCWM), New Bussa

## Overview
This project applies data analytics and machine learning techniques to predict student academic performance using institutional academic records and questionnaire-based study habit data.

## Objectives
- Identify key predictors of academic success
- Develop predictive models
- Provide a performance prediction interface for students

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- Flask
- Matplotlib

## Models Implemented
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

## How to Run
```bash
pip install -r requirements.txt
python scripts/1_data_preprocessing.py
python scripts/2_exploratory_analysis.py
python scripts/3_model_training.py
python scripts/4_model_evaluation.py
python app/app.py

## THEN
git clone https://github.com/your-username/student-academic-performance-prediction.git
cd student-academic-performance-prediction

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/3_model_training.py

python scripts/4_model_evaluation.py

python app/app.py
Open browser:
👉 http://127.0.0.1:5000

📊 Output

Model evaluation metrics (Accuracy, Precision, Recall, F1-score)

Web-based performance prediction form

⚠️ Note

Student data used in this project has been excluded from the repository for privacy reasons.

👤 Author

Adigun Joseph Olusegun
