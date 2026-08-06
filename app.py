
from joblib import load
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)
# ==========================
# Sidebar
# ==========================

st.sidebar.title("❤️ Heart Disease Prediction")

st.sidebar.markdown("## 🤖 Model Information")

st.sidebar.write("**Algorithm:** Support Vector Machine (SVM)")
st.sidebar.write("**Dataset:** Heart Disease UCI")
st.sidebar.write("**Problem Type:** Binary Classification")
st.sidebar.write("**Features:** 14")
st.sidebar.write("**Target:** Heart Disease")

st.sidebar.markdown("---")

st.sidebar.markdown("## 📊 Model Performance")

st.sidebar.metric(
    label="Accuracy",
    value="85.36%"
)

st.sidebar.metric(
    label="F1 Score",
    value="84.62%"
)


st.sidebar.markdown("---")

st.sidebar.info(
    """
This application predicts the likelihood of heart disease using a trained
Support Vector Machine model.
"""
)
st.markdown("""
<h1 style='text-align: center; color:#E63946;'>
❤️ Heart Disease Prediction
</h1>

<p style='text-align:center; font-size:18px; color:gray;'>
Predict whether a patient is likely to have heart disease using a Machine Learning model.
</p>
""", unsafe_allow_html=True)


model = load("SupportVectorClassifier.pkl")

st.markdown("---")

# ==========================
# Personal Information
# ==========================
st.subheader("🩺 Personal Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=28,
        max_value=77,
        value=50,
        step=1
    )

with col2:
    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

st.markdown("---")

# ==========================
# Medical History
# ==========================
st.subheader("🏥 Medical History")

col1, col2 = st.columns(2)

with col1:
    dataset = st.selectbox(
        "Hospital / Data Source",
        [
            "Cleveland",
            "Hungary",
            "Switzerland",
            "VA Long Beach"
        ]
    )

with col2:
    cp = st.selectbox(
        "Chest Pain Type",
        [
            "typical angina",
            "atypical angina",
            "non-anginal",
            "asymptomatic"
        ]
    )

st.markdown("---")

# ==========================
# Clinical Measurements
# ==========================
st.subheader("🩸 Clinical Measurements")

col1, col2 = st.columns(2)

with col1:
    trestbps = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        min_value=80,
        max_value=200,
        value=120
    )

    thalch = st.number_input(
        "Maximum Heart Rate Achieved",
        min_value=60,
        max_value=202,
        value=150
    )

with col2:
    chol = st.number_input(
        "Serum Cholesterol (mg/dL)",
        min_value=85,
        max_value=603,
        value=200
    )

    oldpeak = st.number_input(
        "ST Depression (Oldpeak)",
        min_value=0.0,
        max_value=6.2,
        value=0.0,
        step=0.1
    )

st.markdown("---")

# ==========================
# ECG & Exercise Test
# ==========================
st.subheader("📈 ECG & Exercise Test")

col1, col2 = st.columns(2)

with col1:
    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        [True, False]
    )

    exang = st.selectbox(
        "Exercise-Induced Angina",
        [True, False]
    )

with col2:
    restecg = st.selectbox(
        "Resting ECG",
        [
            "normal",
            "st-t abnormality",
            "lv hypertrophy"
        ]
    )

    slope = st.selectbox(
        "ST Segment Slope",
        [
            "upsloping",
            "flat",
            "downsloping"
        ]
    )

st.markdown("---")

# ==========================
# Angiography
# ==========================
st.subheader("🫀 Angiography")

col1, col2 = st.columns(2)

with col1:
    ca = st.selectbox(
        "Number of Major Vessels",
        [0, 1, 2, 3]
    )

with col2:
    thal = st.selectbox(
        "Thalassemia",
        [
            "normal",
            "fixed defect",
            "reversable defect"
        ]
    )

st.markdown("---")

predict_btn = st.button(
    "🔍 Predict Heart Disease",
    use_container_width=True
)

if predict_btn:
    # ==========================
# Input Validation
# ==========================
    if trestbps <= 0:
        st.error("Resting Blood Pressure must be greater than 0.")
        st.stop()

    if chol <= 0:
        st.error("Serum Cholesterol must be greater than 0.")
        st.stop()

    if thalch <= 0:
        st.error("Maximum Heart Rate must be greater than 0.")
        st.stop()

    if oldpeak < 0:
        st.error("ST Depression (Oldpeak) cannot be negative.")
        st.stop()
    input_data = {
    "age": age,
    "sex": sex,
    "dataset": dataset,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalch": thalch,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal
    }
    input_df = pd.DataFrame([input_data])
    with st.expander("📝 Patient Summary", expanded=True):

        left, right = st.columns(2)

        with left:

            st.metric("Age", age)

            st.metric(
                "Blood Pressure",
                f"{trestbps} mm Hg"
            )

            st.metric(
                "Maximum Heart Rate",
                thalch
            )

            st.metric(
                "Major Vessels",
                ca
            )

        with right:

            st.metric("Sex", sex)

            st.metric(
                "Cholesterol",
                f"{chol} mg/dL"
            )

            st.metric(
                "Chest Pain",
                cp.title()
            )

            st.metric(
                "Thalassemia",
                thal.title()
            )
    input_df["trestbps"] = input_df["trestbps"].replace(0, np.nan)
    input_df["chol"] = input_df["chol"].replace(0, np.nan)
    input_df["oldpeak"] = np.where(input_df["oldpeak"] < 0, np.nan, input_df['oldpeak'])
    with st.spinner("Analyzing patient data..."):
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        no_disease_prob = probability[0]
        disease_prob = probability[1]
        
        st.markdown("---")
        st.subheader("🩺 Prediction Result")

        if prediction == 0:

            st.success("✅ Lower Likelihood of Heart Disease")

        else:
            st.error("⚠️ Higher Likelihood of Heart Disease")
            
        st.markdown("---")

        st.subheader("📊 Prediction Confidence")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "No Heart Disease",
                f"{no_disease_prob*100:.2f}%"
            )

        with col2:
            st.metric(
                "Heart Disease",
                f"{disease_prob*100:.2f}%"
            )
        st.write("### ❤️ Heart Disease Risk")

        st.progress(float(disease_prob))
        
        st.write(
            f"Estimated Risk: **{disease_prob*100:.1f}%**"
        )
        
        if disease_prob < 0.30:

            st.success("🟢 Low Risk")

        elif disease_prob < 0.70:

            st.warning("🟡 Moderate Risk")

        else:

            st.error("🔴 High Risk")
            
        if disease_prob < 0.30:

            st.info("""
        ### Recommendation

        ✔ Maintain a healthy lifestyle.

        ✔ Continue regular exercise.

        ✔ Schedule routine medical check-ups.
        """)

        elif disease_prob < 0.70:

            st.warning("""
        ### Recommendation

        ✔ Monitor cardiovascular health.

        ✔ Improve diet and physical activity.

        ✔ Consult a physician if symptoms occur.
        """)

        else:

            st.error("""
        ### Recommendation

        ✔ Consult a cardiologist promptly.

        ✔ Schedule further clinical evaluation.

        ✔ Follow medical advice carefully.

        ✔ Do not rely solely on this prediction.
        """)
st.markdown("---")

st.caption("""
**Disclaimer**

This application is developed for educational and demonstration purposes only.

The prediction is generated by a Machine Learning model and should **not** be considered a medical diagnosis.

Always consult a qualified healthcare professional for proper medical advice.
""")
st.markdown("---")

st.markdown(
    """
<div style='text-align:center;color:gray;font-size:15px;'>

Developed by <b>Anwar Ansari</b><br>

Heart Disease Prediction using Machine Learning<br>

© 2026 All Rights Reserved

</div>
""",
unsafe_allow_html=True
)