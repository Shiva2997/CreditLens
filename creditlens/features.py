"""Load the Home Credit tables and build one row of features per applicant.

Sources joined on SK_ID_CURR:
  application_train     -> the applicant's own details + TARGET (1 = defaulted)
  bureau + bureau_balance -> loans from OTHER lenders, as reported to the credit bureau
  previous_application  -> the applicant's earlier applications with Home Credit
"""
from pathlib import Path

import numpy as np
import pandas as pd

DAYS_EMPLOYED_ANOMALY = 365243  # code used in the dataset for pensioners / unemployed


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(a, dtype=float) / np.asarray(b, dtype=float)
    out[~np.isfinite(out)] = np.nan
    return out


# ---------------------------------------------------------------------------
# Application table
# ---------------------------------------------------------------------------
def application_features(app: pd.DataFrame) -> pd.DataFrame:
    df = app.copy()

    # Fix the known anomaly: 365243 days employed is a placeholder, not 1000 years.
    df["FLAG_DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY, "DAYS_EMPLOYED"] = np.nan

    # Readable versions of the "days before application" columns.
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25

    # Affordability ratios — the core of any lending decision.
    df["CREDIT_INCOME_RATIO"] = _safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = _safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TERM_MONTHS"] = _safe_div(df["AMT_CREDIT"], df["AMT_ANNUITY"])
    df["CREDIT_GOODS_RATIO"] = _safe_div(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])
    df["EMPLOYED_AGE_RATIO"] = _safe_div(df["YEARS_EMPLOYED"], df["AGE_YEARS"])

    # External credit scores are the strongest predictors in this dataset.
    ext = df[[c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_STD"] = ext.std(axis=1)
    df["EXT_SOURCE_N_MISSING"] = ext.isna().sum(axis=1)

    df = df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])
    return df


# ---------------------------------------------------------------------------
# Credit bureau tables
# ---------------------------------------------------------------------------
def bureau_balance_features(bb: pd.DataFrame) -> pd.DataFrame:
    """Per bureau loan: worst delinquency bucket and share of months paid late."""
    bb = bb.copy()
    dpd = pd.to_numeric(bb["STATUS"], errors="coerce")  # '0'-'5' = days-past-due bucket; C/X -> NaN
    bb["DPD_BUCKET"] = dpd
    bb["IS_LATE"] = (dpd >= 1).astype(float)
    bb["IS_KNOWN"] = dpd.notna().astype(float)
    g = bb.groupby("SK_ID_BUREAU")
    out = pd.DataFrame({
        "BB_MAX_DPD_BUCKET": g["DPD_BUCKET"].max(),
        "BB_LATE_MONTHS": g["IS_LATE"].sum(),
        "BB_KNOWN_MONTHS": g["IS_KNOWN"].sum(),
        "BB_N_MONTHS": g.size(),
    })
    out["BB_LATE_SHARE"] = _safe_div(out["BB_LATE_MONTHS"], out["BB_KNOWN_MONTHS"])
    return out.reset_index()


def bureau_features(bureau: pd.DataFrame, bb: pd.DataFrame | None) -> pd.DataFrame:
    b = bureau.copy()
    if bb is not None:
        b = b.merge(bureau_balance_features(bb), on="SK_ID_BUREAU", how="left")

    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["IS_BAD_DEBT"] = (b["CREDIT_ACTIVE"] == "Bad debt").astype(int)
    b["IS_OVERDUE_NOW"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(int)
    b["IS_CREDIT_CARD"] = (b["CREDIT_TYPE"] == "Credit card").astype(int)
    b["ACTIVE_DEBT"] = np.where(b["IS_ACTIVE"] == 1, b["AMT_CREDIT_SUM_DEBT"], 0.0)
    b["ACTIVE_LIMIT"] = np.where(b["IS_ACTIVE"] == 1, b["AMT_CREDIT_SUM"], 0.0)

    agg = {
        "SK_ID_BUREAU": "count",
        "IS_ACTIVE": "sum",
        "IS_BAD_DEBT": "sum",
        "IS_OVERDUE_NOW": "sum",
        "IS_CREDIT_CARD": "sum",
        "DAYS_CREDIT": ["min", "max", "mean"],
        "CREDIT_DAY_OVERDUE": "max",
        "AMT_CREDIT_MAX_OVERDUE": "max",
        "AMT_CREDIT_SUM": "sum",
        "AMT_CREDIT_SUM_DEBT": "sum",
        "AMT_CREDIT_SUM_OVERDUE": "sum",
        "CNT_CREDIT_PROLONG": "sum",
        "ACTIVE_DEBT": "sum",
        "ACTIVE_LIMIT": "sum",
    }
    if bb is not None:
        agg.update({"BB_MAX_DPD_BUCKET": "max", "BB_LATE_SHARE": "mean", "BB_LATE_MONTHS": "sum"})
    g = b.groupby("SK_ID_CURR").agg(agg)
    g.columns = ["BUREAU_" + "_".join(c).upper() for c in g.columns]
    g = g.rename(columns={
        "BUREAU_SK_ID_BUREAU_COUNT": "BUREAU_N_LOANS",
        "BUREAU_IS_ACTIVE_SUM": "BUREAU_N_ACTIVE",
        "BUREAU_IS_BAD_DEBT_SUM": "BUREAU_N_BAD_DEBT",
        "BUREAU_IS_OVERDUE_NOW_SUM": "BUREAU_N_OVERDUE_NOW",
        "BUREAU_IS_CREDIT_CARD_SUM": "BUREAU_N_CREDIT_CARDS",
    })
    # Utilization: how much of their active credit they are using.
    g["BUREAU_ACTIVE_UTILIZATION"] = _safe_div(g["BUREAU_ACTIVE_DEBT_SUM"], g["BUREAU_ACTIVE_LIMIT_SUM"])
    g["BUREAU_ACTIVE_SHARE"] = _safe_div(g["BUREAU_N_ACTIVE"], g["BUREAU_N_LOANS"])
    return g.reset_index()


# ---------------------------------------------------------------------------
# Previous Home Credit applications
# ---------------------------------------------------------------------------
def previous_features(prev: pd.DataFrame) -> pd.DataFrame:
    p = prev.copy()
    p["IS_REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    p["IS_APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    p["APP_CREDIT_RATIO"] = _safe_div(p["AMT_APPLICATION"], p["AMT_CREDIT"])
    g = p.groupby("SK_ID_CURR").agg(
        PREV_N_APPS=("SK_ID_PREV", "count"),
        PREV_N_REFUSED=("IS_REFUSED", "sum"),
        PREV_N_APPROVED=("IS_APPROVED", "sum"),
        PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        PREV_APP_CREDIT_RATIO_MEAN=("APP_CREDIT_RATIO", "mean"),
        PREV_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),
        PREV_CNT_PAYMENT_MEAN=("CNT_PAYMENT", "mean"),
    )
    g["PREV_REFUSAL_RATE"] = _safe_div(g["PREV_N_REFUSED"], g["PREV_N_APPS"])
    return g.reset_index()


# ---------------------------------------------------------------------------
# Put it together
# ---------------------------------------------------------------------------
def _read(path: Path, **kw):
    for ext in (".csv", ".csv.zip", ".csv.gz"):
        f = path.with_name(path.name + ext)
        if f.exists():
            return pd.read_csv(f, **kw)
    return None


def build_dataset(data_dir: str | Path, sample_frac: float | None = None, seed: int = 42) -> pd.DataFrame:
    """Return one row per applicant with TARGET and all engineered features."""
    data_dir = Path(data_dir)
    app = _read(data_dir / "application_train")
    if app is None:
        raise FileNotFoundError(f"application_train.csv not found in {data_dir}")
    if sample_frac:
        app = app.sample(frac=sample_frac, random_state=seed)
    df = application_features(app)
    ids = set(df["SK_ID_CURR"])

    bureau = _read(data_dir / "bureau")
    if bureau is not None:
        bureau = bureau[bureau["SK_ID_CURR"].isin(ids)]
        bb = _read(data_dir / "bureau_balance",
                   dtype={"SK_ID_BUREAU": "int64", "MONTHS_BALANCE": "int16", "STATUS": "category"})
        if bb is not None:
            bb = bb[bb["SK_ID_BUREAU"].isin(set(bureau["SK_ID_BUREAU"]))]
        df = df.merge(bureau_features(bureau, bb), on="SK_ID_CURR", how="left")
        # No bureau record means zero loans, not "unknown".
        df["BUREAU_N_LOANS"] = df["BUREAU_N_LOANS"].fillna(0)

    prev = _read(data_dir / "previous_application")
    if prev is not None:
        prev = prev[prev["SK_ID_CURR"].isin(ids)]
        df = df.merge(previous_features(prev), on="SK_ID_CURR", how="left")
        df["PREV_N_APPS"] = df["PREV_N_APPS"].fillna(0)

    return df.reset_index(drop=True)
