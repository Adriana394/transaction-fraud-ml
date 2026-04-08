# Fraud Detection Deployment

This folder contains the files used to deploy the trained Random Forest model as a Gradio app on Hugging Face Spaces.

## Try the App

[Open the app on Hugging Face](https://huggingface.co/spaces/Adriana213/fraud-predictor)

## Files

- `app.py`: Gradio interface and prediction function.
- `rf_model_bundle.pkl`: Trained pipeline bundle used by the app.
- `requirements.txt`: Dependencies for the Hugging Face Space.

## Notes

- `app.py` loads `rf_model_bundle.pkl` relative to the deployment folder, so it can be started from different working directories.
- The app uses the selected Random Forest model with a custom probability threshold.
- This is an educational portfolio demo. The `nameDest_fraud_rate` input is a known leakage risk unless it is computed from strictly historical data only.
