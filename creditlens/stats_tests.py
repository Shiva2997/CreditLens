"""Hypothesis tests on risk drivers, written as
hypothesis -> test -> p-value -> effect size -> business meaning."""
import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05

# Categorical drivers: does the default rate differ between groups?
CATEGORICAL_HYPOTHESES = [
    ("NAME_EDUCATION_TYPE", "Default rate differs by education level"),
    ("NAME_INCOME_TYPE", "Default rate differs by income type"),
    ("NAME_CONTRACT_TYPE", "Cash loans and revolving loans default at different rates"),
    ("REGION_RATING_CLIENT", "Region rating is linked to default"),
]

# Numeric drivers: do defaulters and non-defaulters have different distributions?
NUMERIC_HYPOTHESES = [
    ("EXT_SOURCE_MEAN", "Defaulters have lower external credit scores"),
    ("CREDIT_INCOME_RATIO", "Defaulters borrow more relative to their income"),
    ("AGE_YEARS", "Defaulters are younger"),
    ("BUREAU_ACTIVE_UTILIZATION", "Defaulters use more of their existing credit"),
    ("PREV_REFUSAL_RATE", "Defaulters were refused more often in the past"),
]


def chi_square(df: pd.DataFrame, col: str, target: str = "TARGET") -> dict:
    tab = pd.crosstab(df[col].fillna("Missing"), df[target])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    n = tab.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    rates = (tab[1] / tab.sum(axis=1)).sort_values(ascending=False)
    return {
        "test": "Chi-square", "statistic": chi2, "p_value": p, "effect_size": cramers_v,
        "effect_name": "Cramér's V",
        "detail": f"highest: {rates.index[0]} ({rates.iloc[0]:.1%}), lowest: {rates.index[-1]} ({rates.iloc[-1]:.1%})",
    }


def mann_whitney(df: pd.DataFrame, col: str, target: str = "TARGET") -> dict:
    """Non-parametric test: income/ratio columns are heavily skewed, so a t-test's
    normality assumption does not hold."""
    bad = df.loc[df[target] == 1, col].dropna()
    good = df.loc[df[target] == 0, col].dropna()
    u, p = stats.mannwhitneyu(bad, good, alternative="two-sided")
    rank_biserial = 1 - 2 * u / (len(bad) * len(good))  # >0: defaulters tend LOWER, <0: HIGHER
    return {
        "test": "Mann-Whitney U", "statistic": u, "p_value": p, "effect_size": -rank_biserial,
        "effect_name": "Rank-biserial (+ = defaulters higher)",
        "detail": f"median defaulters {bad.median():.3g} vs non-defaulters {good.median():.3g}",
    }


def run_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, h in CATEGORICAL_HYPOTHESES:
        if col in df:
            rows.append({"feature": col, "hypothesis": h, **chi_square(df, col)})
    for col, h in NUMERIC_HYPOTHESES:
        if col in df and df[col].notna().sum() > 50:
            rows.append({"feature": col, "hypothesis": h, **mann_whitney(df, col)})
    out = pd.DataFrame(rows)
    # Bonferroni correction: we run several tests, so tighten the threshold.
    out["p_adjusted"] = np.minimum(out["p_value"] * len(out), 1.0)
    out["conclusion"] = np.where(out["p_adjusted"] < ALPHA, "Supported (reject H0)", "Not supported")
    return out
