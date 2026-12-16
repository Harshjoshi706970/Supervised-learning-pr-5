import json
import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------
# Page config
# --------------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"

# Columns that were derived from `course_start_date` during training
DATE_COLS = {"course_year", "course_month", "course_day"}


# --------------------------------
# Load models + metadata (cached)
# --------------------------------
@st.cache_resource
def load_assets():
    clf = joblib.load(MODEL_DIR / "classification_model.pkl")
    reg = joblib.load(MODEL_DIR / "regression_model.pkl")
    with open(MODEL_DIR / "metadata.json", "r") as f:
        meta = json.load(f)
    return clf, reg, meta


try:
    clf_model, reg_model, meta = load_assets()
except FileNotFoundError:
    st.error(
        "Model files not found. Run the training/saving script first so that the "
        "`models/` folder (with `classification_model.pkl`, `regression_model.pkl` "
        "and `metadata.json`) exists next to `app.py`."
    )
    st.stop()

num_cols = meta["numeric_columns"]
cat_cols = meta["categorical_columns"]
num_defaults = meta["numeric_defaults"]
cat_options = meta["category_options"]
class_labels = meta["class_labels"]

# --------------------------------
# Header
# --------------------------------
st.title("🎓 Student Performance Predictor")
st.write(
    "Enter the student and course details below to predict the **completion status** "
    "and the **final score**."
)

# --------------------------------
# Input form
# --------------------------------
with st.form("prediction_form"):
    st.subheader("Course Start Date")

    # Use the median year/month/day from training data as the default date
    try:
        default_date = datetime.date(
            int(num_defaults.get("course_year", datetime.date.today().year)),
            int(num_defaults.get("course_month", 1)),
            int(num_defaults.get("course_day", 1)),
        )
    except ValueError:
        default_date = datetime.date.today()

    has_date = bool(DATE_COLS & set(num_cols))
    course_date = None
    if has_date:
        course_date = st.date_input("Course start date", value=default_date)

    st.subheader("Numerical Features")
    inputs = {}
    other_num_cols = [c for c in num_cols if c not in DATE_COLS]
    cols = st.columns(3)
    for i, col in enumerate(other_num_cols):
        default = float(num_defaults.get(col, 0.0))
        label = col.replace("_", " ").title()
        with cols[i % 3]:
            if default.is_integer():
                inputs[col] = st.number_input(label, value=int(default), step=1, key=col)
            else:
                inputs[col] = st.number_input(label, value=default, key=col)

    st.subheader("Categorical Features")
    cols = st.columns(3)
    for i, col in enumerate(cat_cols):
        label = col.replace("_", " ").title()
        options = cat_options.get(col, [])
        with cols[i % 3]:
            inputs[col] = st.selectbox(label, options, key=col)

    submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

# --------------------------------
# Prediction
# --------------------------------
if submitted:
    row = dict(inputs)

    # Re-create the date-derived features exactly as in training
    if course_date is not None:
        row["course_year"] = course_date.year
        row["course_month"] = course_date.month
        row["course_day"] = course_date.day

    input_df = pd.DataFrame([row])[num_cols + cat_cols]

    # Classification
    class_pred = clf_model.predict(input_df)[0]
    class_proba = clf_model.predict_proba(input_df)[0]

    # Regression
    score_pred = float(reg_model.predict(input_df)[0])

    st.divider()
    st.subheader("Results")

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Predicted Completion Status", str(class_pred))
        st.caption(f"Confidence: {class_proba.max() * 100:.1f}%")
    with c2:
        st.metric("Predicted Final Score", f"{score_pred:.2f}")

    st.subheader("Class Probabilities")
    proba_df = pd.DataFrame(
        {"Class": class_labels, "Probability": class_proba}
    ).set_index("Class")
    st.bar_chart(proba_df)

    with st.expander("View input data sent to the model"):
        st.dataframe(input_df, use_container_width=True)