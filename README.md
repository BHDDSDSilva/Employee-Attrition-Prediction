# Employee Attrition Prediction using Machine Learning

## Module: COM763 – Advanced Machine Learning

**Student ID:** 22014577 <br>
**Student Name:** BHDDSDSilva

---

# Project Overview

Employee attrition is one of the biggest problems that organizations face. Losing experienced employees can lead to higher costs of recruiting new staff and decreased productivity.

This research project proposes a Machine Learning model which is able to predict whether an employee will leave the company based on multiple variables related to demographics, job description, and performance indicators.

In addition to the machine learning model itself, the end solution consists of a professionally created Streamlit web application for attrition prediction.

---

# Objectives

* Explore and understand the employee attrition dataset.
* Perform data preprocessing and feature engineering.
* Compare multiple machine learning algorithms.
* Select the best-performing model.
* Deploy the final model using Streamlit.

---

# Dataset

Dataset: IBM HR Analytics Employee Attrition & Performance

The dataset contains employee demographic information, job-related attributes, salary information, work-life balance indicators, and performance metrics.

The original IBM HR Analytics Employee Attrition dataset is included in the Data_Set folder for reproducibility and reference.

Target Variable:

**Attrition**

* Yes
* No

---

# Technologies Used

* Python
* Google Colab
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Joblib
* Matplotlib
* Git
* GitHub

---

# Machine Learning Workflow

The following steps were completed during model development:

* Data Loading
* Exploratory Data Analysis (EDA)
* Data Cleaning
* Label Encoding
* Feature Engineering
* Train-Test Split
* Feature Scaling using StandardScaler
* Baseline Model Comparison
* SMOTE
* Cross Validation
* ROC-AUC Evaluation
* Precision-Recall Analysis
* Learning Curve Analysis
* Threshold Analysis
* Error Analysis
* Logistic Regression Explainability
* Final Model Evaluation

---

# Final Machine Learning Model

**Algorithm:** Logistic Regression

The Logistic Regression model was selected as the final model because it provided the best balance between performance, interpretability, and generalization.

---

# Project Structure

```text
22014577_BHDDSDSilva_COM763_Employee-Attrition-Prediction_Project
│
├── Data_Set
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── logistic_regression_model.pkl
├── scaler.pkl
├── label_encoders.pkl
└── 22014577_BHDDSDSilva_ML_Project.ipynb
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/BHDDSDSilva/Employee-Attrition-Prediction.git
```

Move into the project directory:

```bash
cd 22014577_BHDDSDSilva_COM763_Employee-Attrition-Prediction_Project
```

Install required libraries:

```bash
pip install -r requirements.txt
```

---

# Running the Streamlit Application

Run the following command:

```bash
python -m streamlit run app.py
```

The application will open automatically in your web browser.

---

# Application Features

* Professional Streamlit User Interface
* Employee Information Input Form
* Automatic Label Encoding
* Feature Scaling
* Logistic Regression Prediction
* Attrition Probability Display
* Prediction Summary

---

# Model Files

* logistic_regression_model.pkl
* scaler.pkl
* label_encoders.pkl

---

# Future Improvements

* Hyperparameter Optimization
* Explainable AI (SHAP/LIME)
* Cloud Deployment
* Docker Containerization
* Database Integration
* REST API Development

---

# Author

**Student ID:** 22014577 <br>
**Student Name:** BHDDSDSilva <br>
**Module:** COM763 – Advanced Machine Learning <br>
**Assessment Title:** Portfolio Task 1 