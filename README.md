# FinGuard – Intelligent Financial Analytics Platform

FinGuard is a machine-learning-powered financial analytics dashboard built with **Python and Streamlit**. It brings together a credit-risk prediction workflow and customer-complaint classification in one application.

This is an educational portfolio project demonstrating model integration, text classification, data analysis, and interactive dashboard development. It is not a production lending or complaint-management system.

## Application Screenshots

### Credit Risk Predictor
![Credit Risk Predictor](screenshots/Screenshot%201.png)

### Complaint Intelligence
![Complaint Intelligence](screenshots/Screenshot%202.png)

### Model Evaluation Dashboard
![Model Evaluation Dashboard](screenshots/Screenshot%203.png)

## Features

### Credit Risk Predictor
- Estimates loan-default probability from applicant and loan details.
- Uses an XGBoost classification model.
- Displays a probability estimate and Low, Medium, or High risk category.
- Validates applicant and loan inputs.

### Complaint Intelligence
- Predicts a category for customer complaint text using TF-IDF and LinearSVC.
- Applies keyword-based rules to flag potentially urgent complaints.

### Model Evaluation Dashboard
- Presents offline evaluation metrics for the credit-risk and complaint-classification models.
- Includes visual comparisons of model performance.

## Technology Stack

- **Language:** Python
- **Dashboard:** Streamlit
- **Machine learning:** XGBoost, scikit-learn
- **NLP:** TF-IDF, LinearSVC
- **Data processing:** pandas, NumPy, SciPy
- **Model persistence:** Joblib

## Reported Model Performance

These are the offline evaluation scores recorded for this project. They have not been independently reproduced as part of this repository review.

### Credit Risk – XGBoost

| Metric | Score |
|---|---:|
| Accuracy | 94.03% |
| Precision | 97.42% |
| Recall | 74.68% |
| F1-score | 84.55% |
| ROC-AUC | 95.51% |

### Complaint Classification – LinearSVC

| Metric | Score |
|---|---:|
| Accuracy | 67.68% |
| Macro F1-score | 61.80% |
| Weighted F1-score | 66.80% |

## Repository Structure

```text
FinGuard_Final/
├── app.py
├── README.md
├── requirements.txt
├── DATASET_NOTE.txt
├── images/
│   └── finguard_bg.png
├── models/
│   ├── complaint_model.pkl
│   ├── credit_preprocessor.pkl
│   └── credit_xgb_model.json
├── notebooks/
│   ├── FinGuard_Project.ipynb
│   └── complaint_intelligence_analysis.ipynb
└── screenshots/
    ├── Screenshot 1.png
    ├── Screenshot 2.png
    └── Screenshot 3.png
```

## Setup and Run Locally

1. Clone the repository and open its folder.
2. (Recommended) Create and activate a Python virtual environment.
3. Install the pinned dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```bash
   python -m streamlit run app.py
   ```

5. Open the local address printed in the terminal.

The app loads its saved model files from the `models/` directory. Keep those files in place.

## Datasets and Notebooks

The original training datasets are not included in this repository. See [`DATASET_NOTE.txt`](DATASET_NOTE.txt) for details. The Streamlit application uses the saved model files and does not require the raw training CSV files to make predictions.

The notebooks document the analysis and training workflows. To rerun model training, obtain the original datasets separately and update the notebook input paths to the locations on your computer. The notebook outputs are retained as supplied; a fresh end-to-end notebook execution has not been claimed.

## Limitations

- Performance figures are offline evaluation results and do not represent live monitoring or production performance.
- Complaint urgency is flagged using keyword rules; it is not a validated operational triage system.
- The dashboard's predictions may be inaccurate or reflect limitations in the training data.
- The application is intended for demonstration and learning, not real financial decisions.

## Disclaimer

FinGuard is an educational and analytical project. Its predictions are not professional financial advice and must not be used as the sole basis for lending decisions or complaint resolution.
