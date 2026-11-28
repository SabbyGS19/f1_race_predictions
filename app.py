import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="F1 Race Finish Tier Predictor", page_icon="🏎️", layout="wide")

st.title("🏎️ Formula 1 Race Finish Tier Predictor")
st.markdown(
    "Interactive Machine Learning GUI powered by **XGBoost** & **Scikit-Learn Pipeline** "
    "to forecast pre-race finishing probabilities (**Podium**, **Points**, or **Outside Points / DNF**)."
)

MODEL_PATH = "f1_xgb_pipeline.joblib"

if not os.path.exists(MODEL_PATH):
    st.warning(
        "⚠️ Trained model file (`f1_xgb_pipeline.joblib`) not found yet! "
        "Please run `f1_race_prediction.ipynb` (or `train_model.py`) first so the model is trained and saved."
    )
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

pipeline = load_model()

# Sidebar Inputs for Pre-Race Scenario Simulation
st.sidebar.header("🏁 Pre-Race Driver & Car Inputs")

constructor = st.sidebar.selectbox(
    "Constructor (Team)",
    options=[
        "red_bull", "ferrari", "mercedes", "mclaren", "aston_martin",
        "alpine", "williams", "rb", "sauber", "haas"
    ],
    index=0
)

quali_pos = st.sidebar.slider("Qualifying Position (1 = Pole)", min_value=1, max_value=20, value=3)
grid_pos = st.sidebar.slider("Actual Starting Grid Position (after penalties)", min_value=1, max_value=20, value=3)
grid_penalty_delta = grid_pos - quali_pos

st.sidebar.subheader("📊 Recent Form (Last 5–10 Races)")
driver_avg_finish_5 = st.sidebar.slider("Driver Avg Finish (Last 5 Races)", min_value=1.0, max_value=20.0, value=4.2, step=0.1)
driver_avg_points_5 = st.sidebar.slider("Driver Avg Points (Last 5 Races)", min_value=0.0, max_value=25.0, value=14.0, step=0.5)
driver_dnf_rate_10 = st.sidebar.slider("Driver DNF Rate (Last 10 Races)", min_value=0.0, max_value=1.0, value=0.10, step=0.05)

team_avg_points_5 = st.sidebar.slider("Constructor Avg Points (Last 5 Races)", min_value=0.0, max_value=44.0, value=26.0, step=1.0)
team_dnf_rate_10 = st.sidebar.slider("Constructor DNF Rate (Last 10 Races)", min_value=0.0, max_value=1.0, value=0.10, step=0.05)
driver_age = st.sidebar.slider("Driver Age (Years)", min_value=18.0, max_value=45.0, value=27.0, step=0.5)

# Assemble input DataFrame matching exact training schema
input_df = pd.DataFrame([{
    "grid_clean": grid_pos,
    "quali_position": quali_pos,
    "grid_penalty_delta": grid_penalty_delta,
    "driver_avg_finish_5": driver_avg_finish_5,
    "driver_avg_points_5": driver_avg_points_5,
    "driver_dnf_rate_10": driver_dnf_rate_10,
    "team_avg_points_5": team_avg_points_5,
    "team_dnf_rate_10": team_dnf_rate_10,
    "driver_age": driver_age,
    "constructorRef": constructor,
}])

# Run Prediction
pred_class = int(pipeline.predict(input_df)[0])
probs = pipeline.predict_proba(input_df)[0]

tier_map = {
    0: ("🏆 Podium Finish (P1 – P3)", "success"),
    1: ("✅ Points Finish (P4 – P10)", "info"),
    2: ("⚠️ Outside Points / DNF (P11+)", "warning"),
}

label_text, badge_type = tier_map[pred_class]

col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("🎯 Predicted Race Outcome")
    if badge_type == "success":
        st.success(f"### {label_text}")
    elif badge_type == "info":
        st.info(f"### {label_text}")
    else:
        st.warning(f"### {label_text}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Podium Odds (P1–P3)", f"{probs[0]*100:.1f}%")
    m2.metric("Points Odds (P4–P10)", f"{probs[1]*100:.1f}%")
    m3.metric("Out / DNF Odds (P11+)", f"{probs[2]*100:.1f}%")

with col2:
    st.subheader("📈 Probability Distribution")
    chart_df = pd.DataFrame({
        "Finish Tier": ["Podium (P1–P3)", "Points (P4–P10)", "Outside Points / DNF"],
        "Probability (%)": [probs[0]*100, probs[1]*100, probs[2]*100]
    }).set_index("Finish Tier")
    st.bar_chart(chart_df)

with st.expander("🔍 Inspect Model Input Feature Vector"):
    st.dataframe(input_df, use_container_width=True)
