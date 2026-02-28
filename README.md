# Credit Scoring Model - Loan Default Prediction System

A binary classification system that predicts whether a borrower will default on a loan using structured financial data. The project includes synthetic data generation, model training and evaluation, and an interactive Streamlit web application.

## Project Structure

```
credit_scoring_project/
├── data/
│   └── credit_data.csv          # Generated synthetic dataset
├── models/
│   └── model.pkl                # Trained model (best performer)
├── generate_dataset.py          # Synthetic dataset generation
├── train.py                     # Model training & evaluation
├── app.py                       # Streamlit web application
├── requirements.txt             # Python dependencies
├── confusion_matrices.png       # Confusion matrix plots (generated)
├── roc_curves.png               # ROC curve plots (generated)
└── README.md
```

## Installation

1. Clone or download this repository.
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/macOS
   venv\Scripts\activate           # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Generate the Dataset

```bash
python generate_dataset.py
```

This creates `data/credit_data.csv` with 5,000 synthetic borrower records. Default labels are generated using a realistic logistic risk model driven by debt-to-income ratio, credit utilization, late payments, and credit inquiries.

### 2. Train the Models

```bash
python train.py
```

This script:
- Loads the dataset and engineers a composite risk index feature.
- Handles missing values via median imputation and applies standard scaling.
- Trains **Logistic Regression** and **Random Forest** classifiers.
- Prints evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
- Saves confusion matrix and ROC curve plots.
- Persists the best model (by ROC-AUC) to `models/model.pkl`.

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

The web app provides:
- An input form for all borrower features.
- Real-time default probability prediction.
- Risk categorization: **Low Risk** (0-0.3), **Medium Risk** (0.3-0.6), **High Risk** (0.6-1.0).

## Dataset Features

| Feature                | Description                   | Range            |
|------------------------|-------------------------------|------------------|
| age                    | Borrower age                  | 21-60            |
| annual_income          | Annual income in INR          | 200,000-2,000,000|
| employment_years       | Years of employment           | 0-25             |
| loan_amount            | Loan amount in INR            | 50,000-800,000   |
| interest_rate          | Interest rate (%)             | 7-18             |
| credit_utilization     | Credit utilization (%)        | 10-95            |
| debt_to_income_ratio   | Debt-to-income ratio          | 0.1-0.8          |
| late_payments          | Number of late payments       | Poisson(1.5)     |
| credit_history_years   | Years of credit history       | 1-25             |
| existing_loans         | Number of existing loans      | 0-5              |
| credit_inquiries       | Number of credit inquiries    | 0-5              |
| default                | Target (0 = No, 1 = Yes)      | Binary           |

## Model Performance

Performance metrics are printed during training. Both Logistic Regression and Random Forest are compared; the model with the highest ROC-AUC is saved.

## Future Improvements

- Incorporate real-world credit bureau data.
- Add XGBoost / LightGBM for gradient boosting comparison.
- Implement SHAP explanations for model interpretability.
- Add hyperparameter tuning with cross-validation.
- Deploy the application using Docker and cloud hosting.
- Add API endpoint for batch predictions.
