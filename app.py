import streamlit as st
import pandas as pd
import pickle
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Admission Predictor", page_icon="🎓", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
        .main-title {
            font-size: 42px;
            font-weight: 700;
            color: #2e86de;
            text-align: center;
            margin-top: 20px;
        }
        .footer {
            text-align: center;
            margin-top: 60px;
            font-size: 13px;
            color: #888;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">🎓 Student Admission Probability Predictor</h1>', unsafe_allow_html=True)

# Sidebar Inputs
st.sidebar.header("📊 Enter Your Academic Details")
GRE_Score = st.sidebar.slider("GRE Score", 290, 340, 315)
TOEFL_Score = st.sidebar.slider("TOEFL Score", 92, 120, 107)
University_Rating = st.sidebar.slider("University Rating", 1, 5, 3)
SOP = st.sidebar.slider("Statement of Purpose (SOP)", 1.0, 5.0, 3.0)
LOR = st.sidebar.slider("Letter of Recommendation Strength (LOR)", 1.0, 5.0, 3.0)
CGPA = st.sidebar.slider("CGPA", 6.8, 9.92, 8.5)
Research = st.sidebar.selectbox("Research Experience", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# Optional dark/light mode toggle
theme = st.sidebar.radio("Theme", ["Light Mode", "Dark Mode"])
if theme == "Dark Mode":
    st.markdown("""
        <style>
            body { background-color: #0e1117; color: white; }
            .st-emotion-cache-1v0mbdj { background-color: #0e1117; color: white; }
        </style>
    """, unsafe_allow_html=True)

# Load model
with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

# Predict
input_data = np.array([[GRE_Score, TOEFL_Score, University_Rating, SOP, LOR, CGPA, Research]])
prediction = model.predict(input_data)[0] * 100

# Gauge Meter
fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=prediction,
    domain={'x': [0, 1], 'y': [0, 1]},
    title={'text': "Chance of Admission", 'font': {'size': 22}},
    gauge={
        'axis': {'range': [0, 100]},
        'bar': {'color': "#2ecc71"},
        'bgcolor': "white",
        'steps': [
            {'range': [0, 50], 'color': '#f8d7da'},
            {'range': [50, 75], 'color': '#ffeeba'},
            {'range': [75, 100], 'color': '#d4edda'}
        ],
        'threshold': {
            'line': {'color': "red", 'width': 4},
            'thickness': 0.75,
            'value': prediction
        }
    }
))

col1, col2 = st.columns([2, 3])

with col1:
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### 🔍 Key Factors Influencing Admission")
    st.markdown("""
    - **GRE & TOEFL:** Strong scores improve chances.
    - **University Rating:** Top universities are more competitive.
    - **SOP & LOR:** Well-written documents matter.
    - **CGPA:** A high GPA is essential.
    - **Research:** Gives a solid advantage.
    """)

st.markdown("### 📋 Your Input Summary")
col1, col2, col3 = st.columns(3)
col1.metric("GRE", GRE_Score)
col1.metric("TOEFL", TOEFL_Score)
col1.metric("Rating", University_Rating)
col2.metric("SOP", SOP)
col2.metric("LOR", LOR)
col2.metric("Research", "Yes" if Research else "No")
col3.metric("CGPA", CGPA)
col3.metric("Chance (%)", f"{prediction:.2f}%")

# ---------------- DOWNLOAD CSV ---------------- #
st.markdown("### 📥 Download Prediction")
result_df = pd.DataFrame({
    "GRE": [GRE_Score],
    "TOEFL": [TOEFL_Score],
    "University Rating": [University_Rating],
    "SOP": [SOP],
    "LOR": [LOR],
    "CGPA": [CGPA],
    "Research": [Research],
    "Predicted Chance (%)": [round(prediction, 2)]
})
csv = result_df.to_csv(index=False).encode('utf-8')
st.download_button("Download Result as CSV", data=csv, file_name="admission_prediction.csv", mime="text/csv")

# Footer
st.markdown('<div class="footer">🚀 Made by Streamlit</div>', unsafe_allow_html=True)
