# AirlineCX AI – Airline Customer Experience Prediction and Explainable AI

## 1. Project overview

AirlineCX AI is a Python-based machine learning and Flask web application that analyses airline passenger reviews and predicts whether a passenger is likely to recommend an airline. Recommendation is used as a proxy for customer experience, rather than a direct measurement of satisfaction. The system uses XGBoost for web-based predictions and SHAP (SHapley Additive exPlanations) to explain individual predictions.

The project includes exploratory data analysis, data preprocessing, comparative classification experiments, model evaluation and an interactive web interface.

## 2. Main functionality

- Analyse passenger recommendations, service ratings, review volumes and correlations.
- Compare Logistic Regression, Decision Tree, Random Forest and XGBoost classifiers.
- Predict recommendation outcomes and display the estimated positive-class probability.
- Explain individual predictions using the 12 largest absolute SHAP contributions.
- Display the top 15 global feature importance values, descriptive statistics and saved model evaluation metrics.

## 3. Repository structure

Place the separately supplied notebook in the extracted application directory. The following is the recommended repository layout, subject to dataset redistribution permission:

```text
AirlineCX_AI/
├── README.md
├── AirlineCX_analysis.ipynb
├── app.py
├── requirements.txt
├── features.txt
├── model_metrics.json
├── preprocessor.joblib
├── xgboost_classifier.json
├── xgboost_airline_model.pkl
├── Skytrax Airline Review Data.xlsx  # Only if sharing is permitted
├── static/
│   └── style.css
└── templates/
    ├── base.html
    ├── index.html
    ├── predict.html
    ├── analysis.html
    ├── explain.html
    └── evaluation.html
```

`app.py` implements the Flask routes, input validation, prediction and explanations. `features.txt` defines the required input column order. The fitted preprocessor and native XGBoost JSON classifier are required at startup. The pickle file is an alternative complete pipeline export, not required by the current Flask application. `model_metrics.json` contains the exported experimental results.

## 4. Software requirements and installation

- Python 3 (use an environment compatible with the saved model artifacts; the supplied virtual environment contains scikit-learn 1.6.1).
- pip, a web browser, and optionally Git and Jupyter Notebook or Google Colab.
- Flask, pandas, NumPy, scikit-learn, XGBoost, SHAP and joblib.
- openpyxl for Excel loading; matplotlib and seaborn for notebook visualisations.

Extract the application ZIP and open a terminal in the directory containing `app.py`. Create a fresh virtual environment rather than reusing the bundled `.venv`.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install openpyxl matplotlib seaborn notebook
python -m pip install scikit-learn==1.6.1
```

The supplied requirements file does not list openpyxl or notebook visualisation dependencies. The additional commands address this omission. Full training-environment versions have not been verified; if deserialisation fails, reproduce the original training environment and regenerate the artifacts.

## 5. Dataset and configuration

The supplied dataset is `Skytrax Airline Review Data.xlsx`. Place an authorised copy beside `app.py`. The application also recognises `Skytrax Airline Review Data (1).xlsx`, `Skytrax Airline Review Data (1).csv` and `airline_reviews.csv`.

The target column is `recommended` (yes = 1, no = 0). The model uses trip verification, aircraft, traveller type, seat type, route, airline name and seven service ratings: seat comfort, cabin staff service, food and beverages, inflight entertainment, ground service, Wi-Fi connectivity and value for money. Ratings are entered on a 1–5 scale. Missing inputs are handled by the fitted preprocessing pipeline. No database server, API key or user account is required by the supplied application.

The original dataset source URL, licence and redistribution permission must be confirmed by the project author before publishing the workbook. If redistribution is not permitted, omit it and provide authorised acquisition instructions. Prediction and SHAP functionality use saved artifacts; dataset-dependent descriptive statistics require the workbook or supported CSV.

## 6. Running the application

Ensure `preprocessor.joblib`, `xgboost_classifier.json` and `features.txt` are beside `app.py`.

```bash
python app.py
```

Open http://127.0.0.1:5000/ in a browser. Stop the server with Ctrl+C.

| Route | Function |
|---|---|
| `/` | Home page and dataset availability |
| `/predict` | Passenger recommendation prediction |
| `/analysis` | Service statistics and global feature importance |
| `/explain` | Individual SHAP explanation |
| `/evaluation` | Saved model evaluation results |

The application runs with Flask debug mode enabled; use it locally only and disable debug mode before any deployment.

## 7. Running the machine learning notebook

Open `AirlineCX_analysis.ipynb` in Google Colab or Jupyter Notebook. In Colab, upload the workbook to `/content/`. For local execution, replace `/content/Skytrax Airline Review Data.xlsx` with the correct local path and adapt the `/content/` export directories and notebook-specific installation commands.

Run cells sequentially to inspect the dataset, handle missing values and duplicates, perform exploratory analysis, encode categorical features, scale numeric features, create the stratified 80:20 train/test split (random state 42), train the four classifiers, evaluate predictions and calculate SHAP values. Overall rating, review text, review header and date fields are excluded from the feature matrix.

The final cells export the fitted preprocessor, XGBoost classifier, feature list, complete pipeline and evaluation JSON. Copy these outputs into the application directory if retraining. Keep the model, preprocessor and feature list from the same training run.

## 8. Recorded evaluation results

The supplied `model_metrics.json` reports the following values (not independently reproduced):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7878 | 0.6445 | 0.9941 | 0.7820 | 0.9854 |
| Decision Tree | 0.9390 | 0.9082 | 0.9352 | 0.9215 | 0.9711 |
| Random Forest | 0.9448 | 0.9342 | 0.9206 | 0.9274 | 0.9852 |
| XGBoost | 0.9467 | 0.9333 | 0.9271 | 0.9302 | 0.9861 |

XGBoost has the highest recorded accuracy and ROC-AUC in this comparison and is the classifier used in the application. These figures should be interpreted with the methodological limitations below.

## 9. Sample input and testing instructions

No login is required. On the prediction page, try a synthetic example: traveller type `Solo Leisure`, seat type `Economy Class`, seat comfort 4, cabin staff service 5, food and beverages 4, inflight entertainment 3, ground service 4, Wi-Fi 3 and value for money 4. Other fields may be left blank. The exact output depends on the fitted model.

| Test | Procedure | Expected result |
|---|---|---|
| Startup | Run `python app.py` | Home page loads with required artifacts present |
| Prediction | Submit the sample input | Recommendation label and probability displayed |
| Missing inputs | Leave some fields blank | Fitted imputation handles missing values |
| Invalid rating | Submit an out-of-range rating through a local test request | Validation rejects values outside 1–5 |
| SHAP | Submit sample input on `/explain` | Prediction and feature contributions displayed |
| Analysis | Open `/analysis` with authorised dataset | Service averages, recommendation summary and importance displayed |
| Evaluation | Open `/evaluation` | Saved metrics displayed |
| Missing dataset | Temporarily rename the workbook and any alternative dataset | Dataset-dependent analysis unavailable; prediction remains accessible |

These are proposed manual acceptance tests, not confirmed test outcomes. Record actual results, screenshots and any failures after running them. No standalone automated test suite was identified in the supplied application archive.

## 10. Known limitations

- Recommendation is a proxy for satisfaction and does not capture every aspect of passenger experience.
- Review data may contain selection bias, missing values and subjective ratings; generalisation to new airlines or periods is not established.
- The notebook performs some missing-value imputation before splitting the dataset, creating a risk of data leakage. Fit preprocessing on training data only in future experiments.
- Logistic Regression threshold selection uses test-set labels; use a separate validation set to select thresholds and reserve the test set for final evaluation.
- SHAP and feature importance describe model behaviour, not causal effects. Predicted probabilities are not independently calibrated.
- The local Flask prototype is not configured for production deployment. Dependency versions and runtime compatibility require verification.

## 11. Development history and individual contribution

Use Git to record genuine progressive development. Commit completed changes regularly with meaningful messages, for example `Add exploratory review analysis`, `Implement classifier evaluation`, `Add Flask prediction form`, `Integrate SHAP explanations` and `Document installation and test results`. These are suggested messages, not claims about existing commits. No Git history was supplied for verification. Do not fabricate or backdate commits. Retain genuine development evidence and document individual contributions and any third-party or AI assistance in accordance with university requirements.

## 12. Data protection, third-party resources and licensing

Use only authorised research data consistent with the approved ethics application and applicable data protection requirements. Inspect the workbook and notebook outputs for identifying or confidential information before committing them. Do not publish passwords, tokens, private keys or unauthorised copyrighted material. Replace sensitive configuration values with labelled placeholders. Load joblib/pickle artifacts only from trusted sources because deserialisation can execute code.

Third-party resources include Python, Flask, pandas, NumPy, scikit-learn, XGBoost, SHAP, joblib, openpyxl, matplotlib, seaborn and Jupyter. Their respective licences apply. The dataset licence and original source must be verified and documented by the author. No project-wide licence is asserted here; do not assume that academic submission grants redistribution rights.

Exclude `.venv/`, `.idea/`, `__pycache__/`, `.ipynb_checkpoints/`, `.env` and any restricted data from version control using `.gitignore`. Do not upload the university assessment brief to a public repository. Keep the repository access consistent with university instructions.
