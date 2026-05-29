import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💼",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.title {
    font-size: 45px;
    font-weight: bold;
    text-align: center;
    color: #1f4e79;
}

.subtitle {
    font-size: 20px;
    text-align: center;
    color: gray;
}

.stButton>button {
    width: 100%;
    height: 50px;
    background-color: #1f77b4;
    color: white;
    font-size: 20px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================

model = joblib.load("adaboost_classifier_model.pkl")

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("employee_data.csv")

# =========================
# TITLE
# =========================

st.markdown(
    '<p class="title">💼 Employee Salary Prediction</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AdaBoost Classifier ML Project</p>',
    unsafe_allow_html=True
)

st.write("---")

# =========================
# SIDEBAR INPUTS
# =========================

st.sidebar.header("Enter Employee Details")

age = st.sidebar.slider("Age", 18, 60, 30)

experience = st.sidebar.slider("Experience", 0, 20, 5)

working_hours = st.sidebar.slider("Working Hours", 1, 15, 8)

education = st.sidebar.slider(
    "Education Level",
    1,
    4,
    2
)

# =========================
# MAIN SECTION
# =========================

col1, col2 = st.columns(2)

with col1:

    st.subheader("Employee Details")

    st.write(f"✅ Age: {age}")
    st.write(f"✅ Experience: {experience}")
    st.write(f"✅ Working Hours: {working_hours}")
    st.write(f"✅ Education Level: {education}")

    if st.button("Predict Salary"):

        input_data = np.array([
            [age, experience, working_hours, education]
        ])

        prediction = model.predict(input_data)

        if prediction[0] == 0:
            st.error("💰 Predicted Salary: LOW")
        else:
            st.success("💰 Predicted Salary: HIGH")

with col2:

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

# =========================
# HEATMAP
# =========================

st.write("---")

st.subheader("📊 Correlation Heatmap")
# create copy
heatmap_df = df.copy()

# convert text values into numeric
heatmap_df['Salary'] = heatmap_df['Salary'].map({
    'Low': 0,
    'High': 1
})

fig1, ax1 = plt.subplots(figsize=(8,5))

sns.heatmap(
    heatmap_df.corr(),
    annot=True,
    cmap='coolwarm',
    ax=ax1
)

st.pyplot(fig1)

# =========================
# FEATURE IMPORTANCE
# =========================

st.write("---")

st.subheader("📈 Feature Importance")

importance = model.feature_importances_

features = ["Age", "Experience", "Working_Hours", "Education"]

fig2, ax2 = plt.subplots(figsize=(8,5))

ax2.bar(features, importance)

ax2.set_xlabel("Features")
ax2.set_ylabel("Importance")

st.pyplot(fig2)

# =========================
# SCATTER GRAPH
# =========================

st.write("---")

st.subheader("📉 Experience vs Age")

fig3, ax3 = plt.subplots(figsize=(8,5))

ax3.scatter(df["Experience"], df["Age"])

ax3.set_xlabel("Experience")
ax3.set_ylabel("Age")

st.pyplot(fig3)

