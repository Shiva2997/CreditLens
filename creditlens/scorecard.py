"""Turn a probability of default (PD) into a 300–900 credit score with reason codes."""
import numpy as np
import pandas as pd

# Scaling: an applicant with 20:1 odds of repaying scores 650, and every
# doubling of those odds adds 40 points ("points to double the odds", PDO).
BASE_SCORE, BASE_ODDS, PDO = 650, 20, 40
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)
MIN_SCORE, MAX_SCORE = 300, 900

BANDS = [(720, "Excellent"), (660, "Good"), (600, "Fair"), (540, "Poor"), (0, "Very poor")]


def pd_to_score(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    score = OFFSET + FACTOR * np.log((1 - p) / p)
    return np.clip(np.round(score), MIN_SCORE, MAX_SCORE).astype(int)


def score_to_pd(score) -> np.ndarray:
    odds = np.exp((np.asarray(score, dtype=float) - OFFSET) / FACTOR)
    return 1 / (1 + odds)


def band(score: int) -> str:
    return next(name for floor, name in BANDS if score >= floor)


# Plain-English labels for the features most likely to appear as reasons.
LABELS = {
    "EXT_SOURCE_1": "External credit score 1", "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3", "EXT_SOURCE_MEAN": "Average external credit score",
    "EXT_SOURCE_MIN": "Lowest external credit score", "EXT_SOURCE_STD": "Disagreement between external scores",
    "EXT_SOURCE_N_MISSING": "Missing external credit scores",
    "CREDIT_INCOME_RATIO": "Loan amount relative to income",
    "ANNUITY_INCOME_RATIO": "Monthly repayment relative to income",
    "CREDIT_TERM_MONTHS": "Length of the loan", "CREDIT_GOODS_RATIO": "Loan amount vs price of goods",
    "AGE_YEARS": "Age", "YEARS_EMPLOYED": "Years in current job", "EMPLOYED_AGE_RATIO": "Share of life employed",
    "AMT_INCOME_TOTAL": "Income", "AMT_CREDIT": "Loan amount", "AMT_ANNUITY": "Repayment amount",
    "NAME_EDUCATION_TYPE": "Education level", "NAME_INCOME_TYPE": "Income type",
    "OCCUPATION_TYPE": "Occupation", "REGION_RATING_CLIENT": "Region risk rating",
    "BUREAU_ACTIVE_UTILIZATION": "Use of existing credit limits",
    "BUREAU_N_ACTIVE": "Number of active loans elsewhere", "BUREAU_N_LOANS": "Number of past loans",
    "BUREAU_N_OVERDUE_NOW": "Loans currently overdue", "BUREAU_BB_MAX_DPD_BUCKET_MAX": "Worst past delinquency",
    "BUREAU_BB_LATE_SHARE_MEAN": "Share of months paid late", "BUREAU_AMT_CREDIT_SUM_OVERDUE_SUM": "Amount overdue",
    "BUREAU_AMT_CREDIT_SUM_DEBT_SUM": "Total outstanding debt", "BUREAU_DAYS_CREDIT_MAX": "Time since last new loan",
    "PREV_REFUSAL_RATE": "Past applications refused", "PREV_N_REFUSED": "Number of past refusals",
    "BUREAU_BB_LATE_MONTHS_SUM": "Total months paid late", "DAYS_ID_PUBLISH": "Days since ID document changed",
    "BUREAU_CREDIT_DAY_OVERDUE_MAX": "Longest current overdue (days)",
    "BUREAU_AMT_CREDIT_SUM_SUM": "Total credit taken elsewhere", "DAYS_REGISTRATION": "Days since registration changed",
    "BUREAU_AMT_CREDIT_MAX_OVERDUE_MAX": "Largest overdue amount ever", "PREV_N_APPS": "Number of past applications",
    "BUREAU_ACTIVE_SHARE": "Share of loans still active", "FLAG_DAYS_EMPLOYED_ANOM": "Not currently employed",
}


def label(feature: str) -> str:
    return LABELS.get(feature, feature.replace("_", " ").title())


def reason_codes(contrib: pd.DataFrame, raw: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    """For each applicant, the top_k features that pushed their risk UP the most."""
    rows = []
    for idx, row in contrib.iterrows():
        top = row[row > 0].sort_values(ascending=False).head(top_k)
        reasons = []
        for feat, val in top.items():
            raw_val = raw.at[idx, feat] if feat in raw.columns else None
            if isinstance(raw_val, (np.integer,)):
                raw_val = int(raw_val)
            elif isinstance(raw_val, (float, np.floating)):
                raw_val = None if np.isnan(raw_val) else round(float(raw_val), 3)
            reasons.append({"feature": feat, "label": label(feat), "value": raw_val,
                            "impact": round(float(val), 3)})
        rows.append({"index": idx, "reasons": reasons})
    return pd.DataFrame(rows).set_index("index")
