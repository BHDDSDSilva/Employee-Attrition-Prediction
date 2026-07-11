import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="🎯",
    layout="wide"
)


model = joblib.load("logistic_regression_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")


st.sidebar.title("COM763 – Advanced Machine Learning")

st.sidebar.info(
    """
* Project: Employee Attrition Prediction

* Model: Logistic Regression

* Student ID: 22014577

* Student Name: BHDDSDSilva

* Assessment Title: Portfolio Task 1 

"""
)


st.title("📊 Employee Attrition Prediction System 📉")

st.markdown(
"""
Predict whether an employee is likely to leave the company
using the trained Logistic Regression model.
"""
)

st.divider()


st.subheader("👥 Employee Information")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=60,
        value=30
    )

    business_travel = st.selectbox(
        "Business Travel",
        [
            "Non-Travel",
            "Travel_Frequently",
            "Travel_Rarely"
        ]
    )

    daily_rate = st.number_input(
        "Daily Rate",
        min_value=100,
        max_value=2000,
        value=800
    )

    department = st.selectbox(
        "Department",
        [
            "Human Resources",
            "Research & Development",
            "Sales"
        ]
    )

    distance = st.number_input(
        "Distance From Home",
        min_value=1,
        max_value=50,
        value=5
    )

    education = st.selectbox(
        "Education",
        [1,2,3,4,5]
    )

    education_field = st.selectbox(
        "Education Field",
        [
            "Human Resources",
            "Life Sciences",
            "Marketing",
            "Medical",
            "Other",
            "Technical Degree"
        ]
    )

    environment = st.slider(
        "Environment Satisfaction",
        1,
        4,
        3
    )

    gender = st.selectbox(
        "Gender",
        [
            "Female",
            "Male"
        ]
    )

    hourly_rate = st.number_input(
        "Hourly Rate",
        min_value=30,
        max_value=100,
        value=65
    )

    job_involvement = st.selectbox(
        "Job Involvement",
        [1,2,3,4]
    )

    job_level = st.selectbox(
        "Job Level",
        [1,2,3,4,5]
    )

    job_role = st.selectbox(
        "Job Role",
        [
            "Healthcare Representative",
            "Human Resources",
            "Laboratory Technician",
            "Manager",
            "Manufacturing Director",
            "Research Director",
            "Research Scientist",
            "Sales Executive",
            "Sales Representative"
        ]
    )

    job_satisfaction = st.selectbox(
        "Job Satisfaction",
        [1,2,3,4]
    )

    marital_status = st.selectbox(
        "Marital Status",
        [
            "Divorced",
            "Married",
            "Single"
        ]
    )

with col2:

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=1000,
            value=5000
        )

        monthly_rate = st.number_input(
            "Monthly Rate",
            min_value=1000,
            value=10000
        )

        num_companies = st.number_input(
            "Number of Companies Worked",
            min_value=0,
            value=1
        )

        overtime = st.selectbox(
            "Over Time",
            [
                "No",
                "Yes"
            ]
        )

        salary_hike = st.number_input(
            "Percent Salary Hike",
            min_value=0,
            value=15
        )

        performance = st.selectbox(
            "Performance Rating",
            [1,2,3,4]
        )

        relationship = st.selectbox(
            "Relationship Satisfaction",
            [1,2,3,4]
        )

        stock = st.selectbox(
            "Stock Option Level",
            [0,1,2,3]
        )

        total_years = st.number_input(
            "Total Working Years",
            min_value=0,
            value=10
        )

        training = st.number_input(
            "Training Times Last Year",
            min_value=0,
            value=2
        )

        work_life = st.selectbox(
            "Work Life Balance",
            [1,2,3,4]
        )

        years_company = st.number_input(
            "Years At Company",
            min_value=0,
            value=5
        )

        current_role = st.number_input(
            "Years In Current Role",
            min_value=0,
            value=3
        )

        last_promotion = st.number_input(
            "Years Since Last Promotion",
            min_value=0,
            value=1
        )

        current_manager = st.number_input(
            "Years With Current Manager",
            min_value=0,
            value=3
        )

st.divider()

predict = st.button("Predict Employee Attrition")

if predict:

    business_travel = label_encoders["BusinessTravel"].transform([business_travel])[0]

    department = label_encoders["Department"].transform([department])[0]

    education_field = label_encoders["EducationField"].transform([education_field])[0]

    gender = label_encoders["Gender"].transform([gender])[0]

    job_role = label_encoders["JobRole"].transform([job_role])[0]

    marital_status = label_encoders["MaritalStatus"].transform([marital_status])[0]

    overtime = label_encoders["OverTime"].transform([overtime])[0]

    input_data = pd.DataFrame({

        "Age":[age],
        "BusinessTravel":[business_travel],
        "DailyRate":[daily_rate],
        "Department":[department],
        "DistanceFromHome":[distance],
        "Education":[education],
        "EducationField":[education_field],
        "EnvironmentSatisfaction":[environment],
        "Gender":[gender],
        "HourlyRate":[hourly_rate],
        "JobInvolvement":[job_involvement],
        "JobLevel":[job_level],
        "JobRole":[job_role],
        "JobSatisfaction":[job_satisfaction],
        "MaritalStatus":[marital_status],
        "MonthlyIncome":[monthly_income],
        "MonthlyRate":[monthly_rate],
        "NumCompaniesWorked":[num_companies],
        "OverTime":[overtime],
        "PercentSalaryHike":[salary_hike],
        "PerformanceRating":[performance],
        "RelationshipSatisfaction":[relationship],
        "StockOptionLevel":[stock],
        "TotalWorkingYears":[total_years],
        "TrainingTimesLastYear":[training],
        "WorkLifeBalance":[work_life],
        "YearsAtCompany":[years_company],
        "YearsInCurrentRole":[current_role],
        "YearsSinceLastPromotion":[last_promotion],
        "YearsWithCurrManager":[current_manager]

})

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)

    probability = model.predict_proba(scaled_data)

    st.divider()

    st.subheader("📋 Prediction Result")

    if prediction[0] == 1:

        st.error("🚨 The employee is at risk of leaving the company")

    else:

        st.success("🟢 The employee is likely to stay with the company.")

    st.subheader("📈 Prediction Confidence")

    stay = probability[0][0]
    leave = probability[0][1]

    st.write(f"**Stay Probability :** {stay:.2%}")

    st.write(f"**Leave Probability :** {leave:.2%}")

    st.progress(float(leave))

    st.subheader("📝 Input Summary")

    st.dataframe(input_data)