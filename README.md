<div align="center">

# 🔍 CreditLens

### Explainable Credit Default Risk Scorecard

*Predict who will default, explain why, and decide where to draw the line.*

<br>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-189FDD?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-LLM_Explanations-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![pytest](https://img.shields.io/badge/Tests-pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

<br>

[Overview](#-overview) •
[Architecture](#%EF%B8%8F-architecture) •
[Results](#-results) •
[Dashboard](#%EF%B8%8F-dashboard) •
[Quick start](#-quick-start) •
[Methodology](#-methodology) •
[Design decisions](#-design-decisions)

</div>

<br>

## 📌 Overview

Lenders lose money in two ways: approving people who **don't repay**, and rejecting people who **would have**. CreditLens is an end-to-end credit-risk pipeline that helps with both. It:

1. **Combines** a loan application with the applicant's **credit-bureau history** and past applications
2. **Predicts** the probability of default using three models: Logistic Regression, XGBoost and a Neural Network
3. **Converts** that probability into a familiar **300–900 credit score** with the top reasons behind it
4. **Simulates** approval cut-offs to find the one that maximizes profit while controlling risk
5. **Checks** the model for **fairness** and **stability** before anyone relies on it

> **Dataset:** [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle): **307,511 applicants**, 4 linked tables, ~8% default rate. It includes real credit-bureau records, the same kind of data credit bureaus provide to lenders.

<br>

## ✨ Key features

<table>
<tr>
<td width="50%" valign="top">

### 🧱 Multi-source feature engineering
Joins **4 relational tables** into one row per applicant: affordability ratios, credit utilization, month-by-month delinquency history, past refusals and external score aggregates.

### 🤖 Three-model comparison
**Logistic Regression** (the transparent baseline banks trust), **XGBoost** (the accuracy leader on tabular data) and a **Neural Network** (MLP benchmark), all trained on identical features.

### 📏 Industry-standard evaluation
**AUC, Gini, KS**, PR-AUC, Brier score, decile/lift tables, plus ROC and KS charts.

</td>
<td width="50%" valign="top">

### 🧾 Scorecard with reason codes
Converts PD into a **300–900 score** using points-to-double-odds scaling. Each applicant gets their **top 3 risk drivers** from TreeSHAP.

### 💰 Business scenario simulator
Profit and bad rate at every approval rate, with adjustable margin and loss-given-default. Recommends the **profit-maximizing cut-off**.

### ⚖️ Responsible AI
**Fairness checks** (four-fifths rule by gender and age), **PSI** stability monitoring, an auto-generated **model card**, and optional **Gemini** plain-English explanations.

</td>
</tr>
</table>

<br>

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph DATA["📂 Raw data"]
        A[application_train]
        B[bureau]
        C[bureau_balance]
        D[previous_application]
    end

    subgraph FE["🧱 Feature engineering"]
        E[One row per applicant<br/>60+ features]
    end

    subgraph ML["🤖 Modelling"]
        F[Logistic Regression]
        G[XGBoost]
        H[Neural Network]
    end

    subgraph OUT["📊 Decisioning"]
        I[300–900 score<br/>+ reason codes]
        J[Cut-off &<br/>profit simulator]
        K[Fairness · PSI<br/>model card]
    end

    C --> B
    A & B & D --> E
    E --> HT[🧪 Hypothesis tests]
    E --> F & G & H
    F & G & H --> CH{Champion<br/>on validation AUC}
    CH --> I & J & K
    I & J & K --> L[🖥️ Streamlit dashboard]
    I --> M[✨ Gemini explanation]
```

<br>

## 📈 Results

> Evaluated on a **held-out test set (15%, ~46k applicants)** that was never used for training or tuning.

<!-- Fill these in from artifacts/model_comparison.csv after running train.py on the Kaggle data -->

| Model | AUC | Gini | KS | Brier ↓ |
|:---|:---:|:---:|:---:|:---:|
| Logistic Regression | `—` | `—` | `—` | `—` |
| **XGBoost** 🏆 | `—` | `—` | `—` | `—` |
| Neural Network (MLP) | `—` | `—` | `—` | `—` |

<table>
<tr>
<td align="center" width="33%"><h3>—%</h3>of all defaulters are caught in the <b>riskiest 10%</b> of applicants</td>
<td align="center" width="33%"><h3>—%</h3>recommended <b>approval rate</b> (profit-maximizing)</td>
<td align="center" width="33%"><h3>—% → —%</h3><b>bad rate</b>: approve-all vs CreditLens cut-off</td>
</tr>
</table>

<p align="center">
  <img src="docs/images/roc_ks.png" alt="ROC and KS curves" width="90%">
</p>

<p align="center">
  <img src="docs/images/feature_importance.png" alt="Top risk drivers" width="60%">
</p>

<br>

## 🖥️ Dashboard

An interactive **Streamlit** app with five tabs:

| Tab | What you can do |
|:---|:---|
| 📊 **Model performance** | Compare all three models, view ROC/KS curves and the decile table |
| 🔎 **Risk drivers** | Explore hypothesis-test results, SHAP importance and LR coefficients |
| 🎚️ **Cut-off simulator** | Drag sliders for margin, loss-given-default and approval rate; see profit, bad rate and fairness update live |
| 👤 **Applicant lookup** | See any applicant's score, band, PD, decision, reason codes and an AI-written explanation |
| 🛡️ **Governance** | PSI stability, fairness ratios and the full model card |

<p align="center">
  <img src="docs/images/dashboard.png" alt="CreditLens dashboard" width="90%">
</p>

<br>

## 🚀 Quick start

### 1️⃣ Clone and install

```bash
git clone https://github.com/Shiva2997/CreditLens.git
cd CreditLens

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### 2️⃣ Get the data

Download from the [Kaggle competition page](https://www.kaggle.com/c/home-credit-default-risk/data) (accept the rules first) and place these **4 files** in `data/home-credit/`:

```
data/home-credit/
├── application_train.csv
├── bureau.csv
├── bureau_balance.csv
└── previous_application.csv
```

### 3️⃣ Train

```bash
# Quick run on 30% of the data (~2–3 min)
python train.py --data-dir data/home-credit --sample-frac 0.3

# Full run (~5–10 min)
python train.py --data-dir data/home-credit
```

### 4️⃣ Launch the dashboard

```bash
streamlit run app.py
```
Then open **http://localhost:8501**.

<details>
<summary><b>⚙️ Optional extras</b></summary>

<br>

| What | How |
|:---|:---|
| ✨ Gemini explanations | `set GEMINI_API_KEY=your_key` (Windows) · `export GEMINI_API_KEY=your_key` (macOS/Linux) |
| 📒 MLflow experiment tracking | `pip install mlflow`, then `mlflow ui` after training |
| ⚡ Skip the neural network | `python train.py --data-dir data/home-credit --skip-mlp` |
| 🧪 Run unit tests | `pytest -q` |
| 🧬 Try without Kaggle data | `python scripts/make_sample_data.py` then `python train.py --data-dir data/sample` *(synthetic, for testing only)* |

</details>

<br>

## 🔬 Methodology

<details open>
<summary><b>1. Feature engineering: 4 tables → 60+ features</b></summary>

<br>

| Source | Example features | Why it matters |
|:---|:---|:---|
| **Application** | Credit-to-income, annuity-to-income, loan term, age, years employed, external score mean/min/std | Can the applicant afford this loan? |
| **Bureau** | Number of active loans, total debt, **credit utilization**, overdue amounts, bad-debt count | How do they handle credit elsewhere? |
| **Bureau balance** | Worst days-past-due bucket, **share of months paid late** | Their actual repayment behaviour over time |
| **Previous applications** | Number of applications, **refusal rate**, requested vs granted amount | How other lenders judged them before |

Data quality fixes include the known `DAYS_EMPLOYED = 365243` placeholder (turned into a flag), safe division for zero incomes, and treating "no bureau record" as zero loans rather than unknown.

</details>

<details>
<summary><b>2. Hypothesis testing</b></summary>

<br>

Each risk driver is framed as **hypothesis → test → p-value → effect size → business meaning**:

| Hypothesis | Test |
|:---|:---|
| Default rate differs by education / income type / region rating | Chi-square + Cramér's V |
| Defaulters have lower external credit scores | Mann-Whitney U + rank-biserial |
| Defaulters borrow more relative to income | Mann-Whitney U |
| Defaulters use more of their existing credit | Mann-Whitney U |
| Defaulters were refused more often in the past | Mann-Whitney U |

P-values are **Bonferroni-adjusted** for multiple comparisons. Tests run on training data only.

</details>

<details>
<summary><b>3. Models and validation</b></summary>

<br>

```
307k applicants ──► 70% Train ──► fit models
                 ├─► 15% Validation ──► early stopping, champion selection
                 └─► 15% Test ──► final reported numbers (touched once)
```

| Model | Preprocessing | Key settings |
|:---|:---|:---|
| Logistic Regression | Winsorize 1–99% → median impute + missing flags → standardize → one-hot | L2, C = 0.1 |
| XGBoost | Native NaN handling, ordinal-encoded categories | depth 5, lr 0.03, early stopping on validation AUC |
| Neural Network | Same as LR | 64 → 32 ReLU, custom early stopping on validation AUC |

</details>

<details>
<summary><b>4. Scorecard scaling</b></summary>

<br>

$$\text{Score} = \text{Offset} + \text{Factor} \times \ln\left(\frac{1 - PD}{PD}\right)$$

- **Base:** 20:1 odds of repaying = **650 points**
- **PDO:** every doubling of the odds = **+40 points**
- Clipped to **300–900**, then banded: Excellent ≥ 720 · Good ≥ 660 · Fair ≥ 600 · Poor ≥ 540 · Very poor

</details>

<details>
<summary><b>5. Business cut-off simulation</b></summary>

<br>

For every approval rate from 40% to 100%, approve the lowest-risk applicants and compute:

$$\text{Profit} = \text{margin} \times \sum \text{good loans} \;-\; \text{LGD} \times \sum \text{defaulted loans}$$

Defaults: **10% margin**, **60% loss given default**. Both are adjustable in the dashboard. The approval rate with the highest profit is recommended.

</details>

<details>
<summary><b>6. Governance</b></summary>

<br>

| Check | Method | Threshold |
|:---|:---|:---|
| **Stability** | Population Stability Index, train vs test scores | < 0.1 stable · 0.1–0.25 watch · > 0.25 review |
| **Fairness** | Approval-rate ratio by gender and age band | ≥ 0.8 (four-fifths rule) |
| **Documentation** | Auto-generated `model_card.md` | Purpose, data, performance, limitations |

</details>

<br>

## 🧠 Design decisions

| Decision | Reasoning |
|:---|:---|
| 🚫 **Gender excluded from the model** | It's a protected attribute. It's used only afterwards, to audit fairness. |
| 🔒 **Test set touched exactly once** | Tree count, best epoch and champion are all chosen on validation, so test results aren't biased by tuning. |
| 🏆 **Champion chosen only from explainable models** | Lending decisions need reasons. The neural network is a benchmark, not a deployment candidate. |
| 🎯 **No class re-weighting** | Keeps probabilities calibrated, because the score and profit maths use the PD itself, not just the ranking. |
| 📐 **Mann-Whitney instead of t-test** | Income and ratio features are heavily skewed, so normality doesn't hold. |
| ⏱️ **Custom MLP early stopping** | sklearn's version uses accuracy, which is meaningless at 8% defaults (predicting "no default" is already 92% accurate). |
| 🤖 **LLM only rewrites, never decides** | Gemini turns reason codes into plain English; the model makes the decision. There's a template fallback if the API is unavailable. |

<br>

## 📁 Project structure

```
CreditLens/
├── 📄 train.py                  # End-to-end training pipeline
├── 🖥️ app.py                    # Streamlit dashboard
├── 📦 creditlens/
│   ├── features.py              # Table joins & feature engineering
│   ├── stats_tests.py           # Hypothesis tests
│   ├── models.py                # LR, XGBoost, MLP + reason-code contributions
│   ├── metrics.py               # AUC, Gini, KS, Brier, deciles, PSI
│   ├── scorecard.py             # PD → 300–900 score, reason codes
│   ├── business.py              # Cut-off simulation, fairness
│   └── explain_llm.py           # Gemini explanations (with fallback)
├── 🧪 tests/                    # pytest unit tests
├── 🔧 scripts/
│   └── make_sample_data.py      # Synthetic data for testing
├── 🖼️ docs/images/              # README screenshots
├── 📂 data/                     # Kaggle CSVs (git-ignored)
└── 📊 artifacts/                # Models, metrics, charts (git-ignored)
```

<br>

## 📦 Outputs

After `train.py` runs, `artifacts/` contains:

| File | Contents |
|:---|:---|
| `model_comparison.csv` · `metrics.json` | Validation and test metrics for every model |
| `roc_ks.png` · `feature_importance.png` | Charts |
| `decile_table.csv` | Default capture and lift by risk decile |
| `hypothesis_tests.csv` | All test results with adjusted p-values |
| `lr_coefficients.csv` | Logistic Regression coefficients |
| `cutoff_table.csv` | Profit and bad rate at every approval rate |
| `fairness_gender.csv` · `fairness_age_band.csv` | Approval-rate ratios by group |
| `test_scored.csv.gz` | Every test applicant's PD, score, band and reasons |
| `model_card.md` · `run_info.json` | Documentation and run metadata |
| `models/*.joblib` | Trained model pipelines |

<br>

## ⚠️ Limitations

- **No out-of-time validation.** The dataset has no application dates, so the split is random. A real deployment would validate on a later time period.
- **Simplified profit model.** Margin and LGD are assumptions, not actual pricing or recovery data.
- **Reason codes explain the model, not causation.**

## 🛣️ Roadmap

- [ ] Add `installments_payments` and `credit_card_balance` features
- [ ] WoE/IV-binned logistic scorecard (`optbinning`)
- [ ] Hyperparameter search with Optuna
- [ ] Probability calibration plots
- [ ] Deploy the dashboard to Streamlit Community Cloud

<br>

---

<div align="center">

**Built by [Shiva Gupta](https://www.linkedin.com/in/shiva-gupta-70b727278/)** · [GitHub](https://github.com/Shiva2997)

*Data: Home Credit Group via Kaggle. Used for educational purposes.*

</div>
