"""Credit-risk evaluation metrics: AUC, Gini, KS, Brier, decile table and PSI."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_statistic(y_true, p) -> float:
    """Kolmogorov–Smirnov: the largest gap between the cumulative share of
    defaulters and non-defaulters as you move along the score. Banks usually
    want KS above ~0.3–0.4."""
    fpr, tpr, _ = roc_curve(y_true, p)
    return float(np.max(tpr - fpr))


def evaluate(y_true, p) -> dict:
    auc = roc_auc_score(y_true, p)
    return {
        "AUC": round(float(auc), 4),
        "Gini": round(float(2 * auc - 1), 4),  # Gini = 2*AUC - 1, the credit industry's usual form
        "KS": round(ks_statistic(y_true, p), 4),
        "PR_AUC": round(float(average_precision_score(y_true, p)), 4),
        "Brier": round(float(brier_score_loss(y_true, p)), 4),  # lower = better-calibrated probabilities
    }


def decile_table(y_true, p, n_bins: int = 10) -> pd.DataFrame:
    """Rank applicants by predicted risk, split into deciles (1 = riskiest) and
    show how many actual defaulters each decile captures."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), n_bins, labels=range(1, n_bins + 1))
    t = df.groupby("decile", observed=True).agg(n=("y", "size"), defaults=("y", "sum"),
                                                 avg_pd=("p", "mean"), min_pd=("p", "min"))
    t["default_rate"] = t["defaults"] / t["n"]
    t["cum_capture"] = t["defaults"].cumsum() / t["defaults"].sum()
    t["lift"] = t["default_rate"] / df["y"].mean()
    return t.reset_index()


def psi(expected, actual, n_bins: int = 10) -> float:
    """Population Stability Index between two score distributions.
    Rule of thumb: < 0.1 stable, 0.1–0.25 watch, > 0.25 the model needs review."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
