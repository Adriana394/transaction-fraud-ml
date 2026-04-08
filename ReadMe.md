# Fraud Detection Modeling

This repository contains a Python machine learning project for fraud detection on a highly imbalanced online payment dataset. It documents the workflow from exploratory data analysis and feature engineering through model training, threshold tuning, evaluation, and a small Gradio deployment.

## Project Overview

The project uses the [Online Payment Fraud Detection Dataset](https://www.kaggle.com/datasets/jainilcoder/online-payment-fraud-detection) from Kaggle. A preprocessing notebook prepares the raw data, and a modeling notebook compares multiple classifiers for fraud detection.

Key parts of the workflow:

- Exploratory data analysis for class imbalance, skewed transaction amounts, outliers, and transaction-type behavior.
- Feature engineering for account activity and balance-change signals.
- Preprocessing with log transforms, scaling, and categorical encoding.
- Imbalance handling with random undersampling for faster experimentation.
- Model comparison across Logistic Regression, Random Forest, and XGBoost.
- Hyperparameter tuning with Grid Search or randomized search.
- Evaluation with classification reports, confusion matrices, ROC curves, feature importance, and custom probability thresholds.
- A Gradio deployment using the selected Random Forest model bundle.

## Repository Structure

```text
.
|-- notebooks/
|   |-- data_preprocessing.ipynb
|   `-- model_implementation.ipynb
|-- model_config/
|   |-- lr_best_params.json
|   |-- lr_model.pkl
|   |-- rf_best_params.json
|   |-- rf_model.pkl
|   |-- xgb_best_params.json
|   `-- xgb_model.pkl
|-- model_deployment/
|   |-- app.py
|   |-- rf_model_bundle.pkl
|   |-- requirements.txt
|   `-- ReadMe.md
|-- visualization/
|-- requirements.txt
`-- ReadMe.md
```

## How to Run

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

Run the notebooks in order:

1. `notebooks/data_preprocessing.ipynb` - explores the raw Kaggle data and prepares the modeling data.
2. `notebooks/model_implementation.ipynb` - trains, tunes, evaluates, and saves model artifacts.

Run the Gradio demo from the deployment folder:

```bash
cd model_deployment
python app.py
```

You can also open the deployed app here: [Fraud Predictor on Hugging Face Spaces](https://huggingface.co/spaces/Adriana213/fraud-predictor).

## Modeling Notes

The project compares Logistic Regression, Random Forest, and XGBoost. The final deployment uses a Random Forest pipeline with a custom probability threshold selected for stronger fraud detection performance.

Because the dataset is highly imbalanced, the project uses random undersampling to reduce runtime during experimentation. This is useful for a portfolio-scale project, but a production system should evaluate stronger strategies such as cost-sensitive learning, time-aware validation, calibrated probabilities, or more robust sampling approaches.

## Leakage and Production Caveat

The feature `nameDest_fraud_rate` is intentionally documented as a leakage risk. It can be predictive in an offline experiment, but it may include information that would not be available at real prediction time unless it is computed from strictly historical data only.

For production use, this feature should either be removed or rebuilt with time-aware feature engineering. The current repository should be treated as an educational and portfolio project, not as a production-ready fraud detection system.

## Live Demo

This project includes a Gradio app deployed on Hugging Face Spaces:

[Try the fraud predictor](https://huggingface.co/spaces/Adriana213/fraud-predictor)

The app uses the final Random Forest model bundle with the selected custom threshold.
