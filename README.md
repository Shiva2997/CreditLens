# CreditLens — Explainable Credit Default Risk Scorecard

Predicts whether a loan applicant will default, using their application **plus their credit-bureau history**, then turns the prediction into a **300–900 credit score with reason codes** and recommends an approval cut-off for the business.

Built on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset (307k applicants, 4 linked tables).

## What it does

| Step | What | Where |
|---|---|---|
| 1. Data preparation | Joins application, bureau, bureau_balance and previous-application tables into one row per applicant; affordability ratios, credit utilization, delinquency history, past refusals; fixes the `DAYS_EMPLOYED = 365243` anomaly | `creditlens/features.py` |
| 2. Hypothesis testing | Chi-square and Mann-Whitney tests on risk drivers, with effect sizes and Bonferroni correction | `creditlens/stats_tests.py` |
| 3. Modelling | **Logistic Regression**, **XGBoost** and a **neural network (MLP)** on the same features; 70/15/15 train/validation/test split | `creditlens/models.py` |
| 4. Evaluation | AUC, **Gini**, **KS**, PR-AUC, Brier score, decile/lift table, ROC and KS charts | `creditlens/metrics.py` |
| 5. Scorecard & explainability | PD → 300–900 score (points-to-double-odds scaling), TreeSHAP / coefficient-based **reason codes** per applicant | `creditlens/scorecard.py` |
| 6. Business scenarios | Profit and bad rate at every approval rate; profit-maximizing cut-off | `creditlens/business.py` |
| 7. Governance | Population Stability Index (PSI), fairness check (four-fifths rule by gender and age), auto-generated model card | `train.py`, `artifacts/model_card.md` |
| 8. AI explanations | Gemini rewrites reason codes into plain English (template fallback without an API key) | `creditlens/explain_llm.py` |
| 9. Dashboard | Streamlit: model comparison, risk drivers, cut-off simulator with sliders, applicant lookup, governance | `app.py` |

### Design decisions (good interview material)
- **Gender is excluded from the model** and used only to check fairness afterwards.
- **The test set is touched once.** XGBoost's number of trees, the neural network's best epoch, and the champion model are all chosen on the validation set.
- **The champion is chosen among the explainable models** (LR, XGBoost). The neural network is a benchmark; lending decisions need reasons.
- **No class re-weighting**, so predicted probabilities stay calibrated. That matters because the scorecard and profit calculations use the probability itself, not just the ranking.
- **Mann-Whitney instead of a t-test** because income and ratio features are heavily skewed.
- **The MLP uses a custom early-stopping loop on validation AUC.** sklearn's built-in early stopping uses accuracy, which is meaningless at an 8% default rate.

## How to run

```bash
pip install -r requirements.txt

# 1. Get the data: download from Kaggle and unzip into data/home-credit/
#    Needed: application_train.csv, bureau.csv, bureau_balance.csv, previous_application.csv
#    (kaggle CLI: kaggle competitions download -c home-credit-default-risk)

# 2. Train (about 5–10 minutes on a laptop for the full data)
python train.py --data-dir data/home-credit
#    quicker first run:  python train.py --data-dir data/home-credit --sample-frac 0.3

# 3. Dashboard
streamlit run app.py

# Optional: Gemini explanations
export GEMINI_API_KEY=your_key      # Windows PowerShell:  $env:GEMINI_API_KEY="your_key"

# Tests
pytest -q
```

No Kaggle data yet? `python scripts/make_sample_data.py` creates a **synthetic** sample with the same table layout, so you can check that everything runs (`python train.py --data-dir data/sample`). Don't report numbers from the synthetic data.

## Outputs (`artifacts/`)
`model_comparison.csv`, `metrics.json`, `decile_table.csv`, `roc_ks.png`, `hypothesis_tests.csv`, `feature_importance.png`, `lr_coefficients.csv`, `cutoff_table.csv`, `fairness_*.csv`, `test_scored.csv.gz`, `model_card.md`, `run_info.json`, `models/*.joblib`.
If MLflow is installed (`pip install mlflow`), every run is also logged as an experiment.

## Results (fill in after training on the real data)

| Model | AUC | Gini | KS |
|---|---|---|---|
| Logistic Regression | | | |
| XGBoost | | | |
| Neural Network (MLP) | | | |

- Riskiest 10% of applicants contain __% of defaulters
- Recommended approval rate: __%, bad rate __% vs __% if approving everyone

## Limitations
- The data has no application dates, so validation is a random split, not out-of-time.
- Profit uses simplified assumptions (10% margin, 60% loss given default), adjustable in the dashboard.
- Reason codes explain the model's behaviour, not causation.
