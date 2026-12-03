"""Business view: what happens to risk and profit at different approval cut-offs,
and whether the decisions treat groups fairly."""
import numpy as np
import pandas as pd

# Simple, clearly stated assumptions — change them in the dashboard.
DEFAULT_MARGIN = 0.10  # net interest earned over a good loan's life, as a share of the loan
DEFAULT_LGD = 0.60     # loss given default: share of the loan lost when a borrower defaults


def cutoff_table(y, pd_hat, credit, margin=DEFAULT_MARGIN, lgd=DEFAULT_LGD,
                 rates=np.arange(0.40, 1.001, 0.05)) -> pd.DataFrame:
    """Approve the lowest-risk X% of applicants and measure the outcome on held-out data."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(pd_hat), "credit": np.asarray(credit, dtype=float)})
    df = df.sort_values("p").reset_index(drop=True)
    n, base_bad = len(df), df["y"].mean()
    rows = []
    for r in rates:
        k = int(round(n * r))
        ap = df.iloc[:k]
        goods, bads = ap[ap["y"] == 0], ap[ap["y"] == 1]
        profit = margin * goods["credit"].sum() - lgd * bads["credit"].sum()
        rows.append({
            "approval_rate": round(float(r), 2),
            "max_pd_approved": float(ap["p"].max()) if k else np.nan,
            "approved": k,
            "bad_rate": float(ap["y"].mean()) if k else np.nan,
            "defaults_avoided_pct": 1 - bads.shape[0] / max(df["y"].sum(), 1),
            "expected_profit": float(profit),
        })
    t = pd.DataFrame(rows)
    # Benchmark: approving everyone (no model).
    all_profit = margin * df.loc[df.y == 0, "credit"].sum() - lgd * df.loc[df.y == 1, "credit"].sum()
    t["profit_vs_approve_all"] = t["expected_profit"] - all_profit
    t.attrs["base_bad_rate"] = base_bad
    return t


def best_cutoff(table: pd.DataFrame) -> pd.Series:
    return table.loc[table["expected_profit"].idxmax()]


def fairness_table(groups: pd.Series, approved: np.ndarray) -> pd.DataFrame:
    """Approval rate per group and the disparate-impact ratio (lowest / highest).
    The common 'four-fifths rule' flags a ratio below 0.8."""
    df = pd.DataFrame({"group": groups.fillna("Missing").to_numpy(), "approved": approved})
    t = df.groupby("group").agg(n=("approved", "size"), approval_rate=("approved", "mean")).reset_index()
    t["ratio_to_highest"] = t["approval_rate"] / t["approval_rate"].max()
    t["flag"] = np.where(t["ratio_to_highest"] < 0.8, "Below 0.8 — review", "OK")
    return t
