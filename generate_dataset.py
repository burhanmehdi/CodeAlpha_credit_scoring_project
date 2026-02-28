"""
Generate a synthetic credit scoring dataset with 5,000 records.

Default probability is derived from realistic risk logic based on
debt-to-income ratio, credit utilization, late payments, and credit inquiries.
"""

import os
import numpy as np
import pandas as pd

SEED = 42
N_SAMPLES = 5000
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "credit_data.csv")


def generate_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate borrower feature columns."""
    data = {
        "age": rng.integers(21, 61, size=n),
        "annual_income": rng.integers(200_000, 2_000_001, size=n),
        "employment_years": rng.integers(0, 26, size=n),
        "loan_amount": rng.integers(50_000, 800_001, size=n),
        "interest_rate": rng.uniform(7.0, 18.0, size=n).round(2),
        "credit_utilization": rng.uniform(10.0, 95.0, size=n).round(2),
        "debt_to_income_ratio": rng.uniform(0.1, 0.8, size=n).round(3),
        "late_payments": rng.poisson(lam=1.5, size=n),
        "credit_history_years": rng.integers(1, 26, size=n),
        "existing_loans": rng.integers(0, 6, size=n),
        "credit_inquiries": rng.integers(0, 6, size=n),
    }
    return pd.DataFrame(data)


def compute_default(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """
    Compute default target using a logistic risk model.

    Higher debt_to_income_ratio, credit_utilization, late_payments,
    and credit_inquiries increase default probability.
    """
    # Normalize risk factors to 0-1 scale
    dti_norm = (df["debt_to_income_ratio"] - 0.1) / (0.8 - 0.1)
    cu_norm = (df["credit_utilization"] - 10.0) / (95.0 - 10.0)
    lp_norm = df["late_payments"] / df["late_payments"].max()
    ci_norm = df["credit_inquiries"] / 5.0
    ir_norm = (df["interest_rate"] - 7.0) / (18.0 - 7.0)

    # Protective factors (higher = less risk)
    income_norm = (df["annual_income"] - 200_000) / (2_000_000 - 200_000)
    ch_norm = (df["credit_history_years"] - 1) / (25 - 1)

    # Logit score: positive coefficients for risk factors, negative for protective
    logit = (
        -4.2
        + 3.0 * dti_norm
        + 2.0 * cu_norm
        + 2.5 * lp_norm
        + 1.5 * ci_norm
        + 1.0 * ir_norm
        - 1.5 * income_norm
        - 0.8 * ch_norm
    )

    prob_default = 1 / (1 + np.exp(-logit))
    default = (rng.random(len(df)) < prob_default).astype(int)
    return default


def introduce_missing_values(df: pd.DataFrame, rng: np.random.Generator,
                             frac: float = 0.02) -> pd.DataFrame:
    """Introduce a small fraction of missing values for realism."""
    df = df.copy()
    cols_to_corrupt = ["employment_years", "credit_history_years", "annual_income"]
    n_missing = int(len(df) * frac)
    for col in cols_to_corrupt:
        idx = rng.choice(df.index, size=n_missing, replace=False)
        df.loc[idx, col] = np.nan
    return df


def main() -> None:
    rng = np.random.default_rng(SEED)

    print(f"Generating {N_SAMPLES} synthetic credit records...")
    df = generate_features(N_SAMPLES, rng)
    df["default"] = compute_default(df, rng)

    # Introduce a small amount of missing data for realistic preprocessing
    df = introduce_missing_values(df, rng)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    default_rate = df["default"].mean()
    print(f"Dataset saved to {OUTPUT_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Default rate: {default_rate:.2%}")
    print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")


if __name__ == "__main__":
    main()
