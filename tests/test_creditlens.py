import numpy as np
import pandas as pd
import pytest

from creditlens import business, metrics, scorecard
from creditlens.features import application_features, bureau_balance_features, build_dataset


# --- metrics -------------------------------------------------------------------
def test_perfect_model_metrics():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    m = metrics.evaluate(y, p)
    assert m["AUC"] == 1.0 and m["Gini"] == 1.0 and m["KS"] == 1.0


def test_gini_is_two_auc_minus_one():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.random(500) * 0.5 + y * 0.2
    m = metrics.evaluate(y, p)
    assert m["Gini"] == pytest.approx(2 * m["AUC"] - 1, abs=1e-3)


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert metrics.psi(a, a) < 1e-6
    assert metrics.psi(a, a + 1.5) > 0.25


def test_decile_table_captures_all_defaults():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    t = metrics.decile_table(y, rng.random(1000))
    assert t["n"].sum() == 1000 and t["cum_capture"].iloc[-1] == pytest.approx(1.0)


# --- scorecard -----------------------------------------------------------------
def test_score_monotonic_and_bounded():
    s = scorecard.pd_to_score([0.001, 0.05, 0.2, 0.5, 0.99])
    assert all(np.diff(s) < 0)  # higher risk -> lower score
    assert s.min() >= 300 and s.max() <= 900


def test_base_odds_give_base_score():
    p = 1 / (1 + scorecard.BASE_ODDS)  # odds of repaying = 20:1
    assert scorecard.pd_to_score([p])[0] == scorecard.BASE_SCORE


def test_pdo_doubling():
    p1 = 1 / (1 + 20)
    p2 = 1 / (1 + 40)  # double the odds
    s1, s2 = scorecard.pd_to_score([p1, p2])
    assert s2 - s1 == scorecard.PDO


# --- features ------------------------------------------------------------------
def test_days_employed_anomaly_is_flagged_and_removed():
    app = pd.DataFrame({
        "SK_ID_CURR": [1, 2], "DAYS_BIRTH": [-10000, -20000], "DAYS_EMPLOYED": [-1000, 365243],
        "AMT_CREDIT": [100.0, 200.0], "AMT_INCOME_TOTAL": [50.0, 0.0], "AMT_ANNUITY": [10.0, 20.0],
        "AMT_GOODS_PRICE": [90.0, 200.0], "EXT_SOURCE_2": [0.5, 0.6],
    })
    f = application_features(app)
    assert f["FLAG_DAYS_EMPLOYED_ANOM"].tolist() == [0, 1]
    assert np.isnan(f.loc[1, "YEARS_EMPLOYED"])
    assert np.isnan(f.loc[1, "CREDIT_INCOME_RATIO"])  # divide by zero income -> NaN, not inf


def test_bureau_balance_late_share():
    bb = pd.DataFrame({"SK_ID_BUREAU": [1, 1, 1, 1], "MONTHS_BALANCE": [0, -1, -2, -3],
                       "STATUS": ["0", "1", "C", "X"]})
    out = bureau_balance_features(bb).iloc[0]
    assert out["BB_MAX_DPD_BUCKET"] == 1
    assert out["BB_LATE_SHARE"] == pytest.approx(0.5)  # 1 late out of 2 known months


def test_build_dataset_on_sample(tmp_path):
    import subprocess, sys
    subprocess.run([sys.executable, "scripts/make_sample_data.py", "--out", str(tmp_path), "--n", "500"], check=True)
    df = build_dataset(tmp_path)
    assert len(df) == 500 and df["SK_ID_CURR"].is_unique
    assert {"BUREAU_N_LOANS", "PREV_REFUSAL_RATE", "EXT_SOURCE_MEAN"} <= set(df.columns)


# --- business ------------------------------------------------------------------
def test_cutoff_table_better_than_random():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    p = 0.3 * y + 0.7 * rng.random(2000)  # an informative model
    t = business.cutoff_table(y, p, np.full(2000, 1000.0))
    assert t.iloc[0]["bad_rate"] < y.mean()
    assert t.iloc[-1]["approval_rate"] == 1.0 and t.iloc[-1]["profit_vs_approve_all"] == 0


def test_fairness_flag():
    g = pd.Series(["A"] * 10 + ["B"] * 10)
    approved = np.array([1] * 10 + [1] * 5 + [0] * 5)
    t = business.fairness_table(g, approved).set_index("group")
    assert t.loc["B", "ratio_to_highest"] == pytest.approx(0.5)
    assert t.loc["B", "flag"].startswith("Below")
