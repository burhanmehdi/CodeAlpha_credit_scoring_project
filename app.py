"""
Streamlit web application for Credit Scoring – Loan Default Prediction.

Loads the trained model and provides an interactive form for real-time
default probability prediction.
"""

import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

RISK_THRESHOLDS = {
    "Low Risk": (0.0, 0.3),
    "Medium Risk": (0.3, 0.6),
    "High Risk": (0.6, 1.0),
}

RISK_COLORS = {
    "Low Risk": "#28a745",
    "Medium Risk": "#ffc107",
    "High Risk": "#dc3545",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """Load the persisted model pipeline."""
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file not found at `{MODEL_PATH}`. "
            "Please run `python train.py` first."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


def classify_risk(probability: float) -> str:
    """Map a default probability to a risk category."""
    for label, (low, high) in RISK_THRESHOLDS.items():
        if low <= probability < high:
            return label
    return "High Risk"


def build_input_dataframe(inputs: dict) -> pd.DataFrame:
    """Convert user inputs into a DataFrame matching training features."""
    df = pd.DataFrame([inputs])
    # Recreate the composite risk_index feature used during training
    max_late = max(inputs["late_payments"], 1)
    df["risk_index"] = (
        inputs["debt_to_income_ratio"] * 0.3
        + (inputs["credit_utilization"] / 100) * 0.25
        + (inputs["late_payments"] / max_late) * 0.25
        + (inputs["credit_inquiries"] / 5) * 0.2
    )
    return df


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Credit Scoring - Loan Default Prediction",
        page_icon="🏦",
        layout="centered",
    )

    st.title("Credit Scoring Model")
    st.subheader("Loan Default Prediction System")
    st.markdown("---")

    model = load_model()

    # --- Input form ---
    st.markdown("### Borrower Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=21, max_value=60, value=35)
        annual_income = st.number_input(
            "Annual Income (INR)", min_value=200_000, max_value=2_000_000,
            value=800_000, step=50_000,
        )
        employment_years = st.number_input(
            "Employment Years", min_value=0, max_value=25, value=5,
        )
        loan_amount = st.number_input(
            "Loan Amount (INR)", min_value=50_000, max_value=800_000,
            value=300_000, step=10_000,
        )
        interest_rate = st.slider(
            "Interest Rate (%)", min_value=7.0, max_value=18.0, value=10.0,
            step=0.1,
        )

    with col2:
        credit_utilization = st.slider(
            "Credit Utilization (%)", min_value=10.0, max_value=95.0,
            value=45.0, step=0.5,
        )
        debt_to_income_ratio = st.slider(
            "Debt-to-Income Ratio", min_value=0.1, max_value=0.8,
            value=0.35, step=0.01,
        )
        late_payments = st.number_input(
            "Late Payments", min_value=0, max_value=20, value=1,
        )
        credit_history_years = st.number_input(
            "Credit History (Years)", min_value=1, max_value=25, value=8,
        )
        existing_loans = st.number_input(
            "Existing Loans", min_value=0, max_value=5, value=1,
        )

    credit_inquiries = st.number_input(
        "Credit Inquiries", min_value=0, max_value=5, value=1,
    )

    st.markdown("---")

    # --- Prediction ---
    if st.button("Predict Default Risk", type="primary", use_container_width=True):
        inputs = {
            "age": age,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "loan_amount": loan_amount,
            "interest_rate": interest_rate,
            "credit_utilization": credit_utilization,
            "debt_to_income_ratio": debt_to_income_ratio,
            "late_payments": late_payments,
            "credit_history_years": credit_history_years,
            "existing_loans": existing_loans,
            "credit_inquiries": credit_inquiries,
        }

        input_df = build_input_dataframe(inputs)
        probability = model.predict_proba(input_df)[0][1]
        risk_label = classify_risk(probability)
        color = RISK_COLORS[risk_label]

        st.markdown("### Prediction Results")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric("Default Probability", f"{probability:.2%}")
        with res_col2:
            st.markdown(
                f"<h3 style='color:{color}; text-align:center;'>"
                f"{risk_label}</h3>",
                unsafe_allow_html=True,
            )

        # Progress bar as a visual gauge
        st.progress(min(probability, 1.0))

        if risk_label == "Low Risk":
            st.success("The borrower has a low probability of defaulting.")
        elif risk_label == "Medium Risk":
            st.warning("The borrower shows moderate default risk. Further review recommended.")
        else:
            st.error("The borrower has a high probability of defaulting. Caution advised.")


if __name__ == "__main__":
    main()
