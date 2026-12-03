"""Generate a synthetic sample with the same table layout as Kaggle's Home Credit
Default Risk data, so the pipeline can be tested without the real files.

The numbers are fake. Only use them to check that the code runs; report results
from the real Kaggle data.

Usage:
    python scripts/make_sample_data.py --out data/sample --n 20000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(n: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    ids = np.arange(100001, 100001 + n)

    # --- application_train -------------------------------------------------
    age_days = rng.integers(21 * 365, 69 * 365, n)
    employed = -rng.integers(30, 40 * 365, n).astype(float)
    pensioner = rng.random(n) < 0.18
    employed[pensioner] = 365243  # the real dataset's anomaly code for "not employed"
    income = np.round(rng.lognormal(11.9, 0.5, n), -2)
    credit = np.round(income * rng.uniform(0.5, 6, n), -3)
    annuity = np.round(credit / rng.uniform(10, 40, n), 1)
    ext = [np.clip(rng.beta(4, 3, n), 0, 1) for _ in range(3)]
    for i, rate in enumerate([0.56, 0.002, 0.2]):  # EXT_SOURCE_1 is mostly missing in the real data
        ext[i][rng.random(n) < rate] = np.nan

    edu = rng.choice(
        ["Secondary / secondary special", "Higher education", "Incomplete higher",
         "Lower secondary", "Academic degree"], n, p=[0.71, 0.24, 0.033, 0.012, 0.005])
    inc_type = np.where(pensioner, "Pensioner", rng.choice(
        ["Working", "Commercial associate", "State servant"], n, p=[0.62, 0.28, 0.10]))
    gender = rng.choice(["F", "M"], n, p=[0.66, 0.34])

    app = pd.DataFrame({
        "SK_ID_CURR": ids,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": gender,
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n, p=[0.34, 0.66]),
        "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n, p=[0.69, 0.31]),
        "CNT_CHILDREN": rng.poisson(0.4, n),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": np.round(credit * rng.uniform(0.8, 1.0, n), -3),
        "NAME_INCOME_TYPE": inc_type,
        "NAME_EDUCATION_TYPE": edu,
        "NAME_FAMILY_STATUS": rng.choice(
            ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"], n,
            p=[0.64, 0.15, 0.1, 0.06, 0.05]),
        "NAME_HOUSING_TYPE": rng.choice(
            ["House / apartment", "With parents", "Municipal apartment", "Rented apartment"], n,
            p=[0.89, 0.05, 0.04, 0.02]),
        "OCCUPATION_TYPE": np.where(rng.random(n) < 0.31, None, rng.choice(
            ["Laborers", "Sales staff", "Core staff", "Managers", "Drivers"], n)),
        "DAYS_BIRTH": -age_days,
        "DAYS_EMPLOYED": employed,
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n).astype(float),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.74, 0.16]),
        "EXT_SOURCE_1": ext[0], "EXT_SOURCE_2": ext[1], "EXT_SOURCE_3": ext[2],
    })

    # --- bureau: past loans reported by other lenders -----------------------
    n_loans = rng.poisson(5, n)
    b_curr = np.repeat(ids, n_loans)
    m = len(b_curr)
    b_sum = np.round(rng.lognormal(12, 1, m), -2)
    active = rng.random(m) < 0.37
    risk_person = pd.Series(rng.random(n), index=ids)  # hidden "true risk" used to link tables
    person_risk = risk_person.loc[b_curr].to_numpy()
    overdue_flag = rng.random(m) < 0.02 + 0.15 * person_risk ** 3
    bureau = pd.DataFrame({
        "SK_ID_CURR": b_curr,
        "SK_ID_BUREAU": np.arange(5000000, 5000000 + m),
        "CREDIT_ACTIVE": np.where(active, "Active",
                                  np.where(rng.random(m) < 0.995, "Closed", "Bad debt")),
        "DAYS_CREDIT": -rng.integers(1, 2900, m),
        "CREDIT_DAY_OVERDUE": np.where(overdue_flag, rng.integers(1, 300, m), 0),
        "DAYS_CREDIT_ENDDATE": rng.integers(-2900, 3000, m).astype(float),
        "AMT_CREDIT_MAX_OVERDUE": np.where(overdue_flag, b_sum * rng.uniform(0, 0.3, m), 0.0),
        "CNT_CREDIT_PROLONG": rng.poisson(0.01, m),
        "AMT_CREDIT_SUM": b_sum,
        "AMT_CREDIT_SUM_DEBT": np.where(active, b_sum * np.clip(rng.beta(2, 2, m) + 0.3 * person_risk, 0, 1.2), 0.0),
        "AMT_CREDIT_SUM_OVERDUE": np.where(overdue_flag & active, b_sum * rng.uniform(0, 0.1, m), 0.0),
        "CREDIT_TYPE": rng.choice(["Consumer credit", "Credit card", "Car loan", "Mortgage", "Microloan"],
                                  m, p=[0.73, 0.23, 0.02, 0.01, 0.01]),
    })

    # --- bureau_balance: monthly status of each bureau loan -----------------
    months = rng.integers(1, 25, m)
    bb_id = np.repeat(bureau["SK_ID_BUREAU"].to_numpy(), months)
    bb_month = -np.concatenate([np.arange(k) for k in months])
    bb_risk = np.repeat(person_risk, months)
    late = rng.random(len(bb_id)) < 0.01 + 0.12 * bb_risk ** 3
    status = np.where(late, rng.choice(["1", "2", "3", "5"], len(bb_id), p=[0.8, 0.1, 0.05, 0.05]),
                      rng.choice(["0", "C", "X"], len(bb_id), p=[0.5, 0.35, 0.15]))
    bureau_balance = pd.DataFrame({"SK_ID_BUREAU": bb_id, "MONTHS_BALANCE": bb_month, "STATUS": status})

    # --- previous_application: past applications with Home Credit ----------
    n_prev = rng.poisson(4, n)
    p_curr = np.repeat(ids, n_prev)
    k = len(p_curr)
    p_risk = risk_person.loc[p_curr].to_numpy()
    p_app = np.round(rng.lognormal(11.5, 1, k), -2)
    prev = pd.DataFrame({
        "SK_ID_PREV": np.arange(1000000, 1000000 + k),
        "SK_ID_CURR": p_curr,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Consumer loans", "Revolving loans"], k),
        "AMT_APPLICATION": p_app,
        "AMT_CREDIT": np.round(p_app * rng.uniform(0.8, 1.2, k), -2),
        "NAME_CONTRACT_STATUS": np.where(rng.random(k) < 0.08 + 0.35 * p_risk, "Refused",
                                         rng.choice(["Approved", "Canceled", "Unused offer"], k, p=[0.78, 0.2, 0.02])),
        "DAYS_DECISION": -rng.integers(1, 2900, k),
        "CNT_PAYMENT": rng.choice([6, 12, 24, 36, 48], k).astype(float),
    })

    # --- target: default flag driven by a realistic mix of risk factors ----
    with np.errstate(all="ignore"):
        stack = np.vstack(ext)
        ext_mean = np.nansum(stack, axis=0) / np.maximum((~np.isnan(stack)).sum(axis=0), 1)
        ext_mean[(~np.isnan(stack)).sum(axis=0) == 0] = np.nan
    ext_mean = np.where(np.isnan(ext_mean), 0.5, ext_mean)
    logit = (
        -2.75
        - 4.0 * (ext_mean - 0.5)
        + 2.2 * (risk_person.to_numpy() - 0.5)
        + 0.35 * np.log(credit / income)
        + 0.015 * (40 - age_days / 365)
        + 0.25 * (edu == "Lower secondary") - 0.3 * (edu == "Higher education")
        + 0.2 * (gender == "M")
        + 0.25 * (app["REGION_RATING_CLIENT"].to_numpy() - 2)
    )
    pd_true = 1 / (1 + np.exp(-logit))
    app.insert(1, "TARGET", (rng.random(n) < pd_true).astype(int))
    return app, bureau, bureau_balance, prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    app, bureau, bb, prev = make(args.n)
    app.to_csv(out / "application_train.csv", index=False)
    bureau.to_csv(out / "bureau.csv", index=False)
    bb.to_csv(out / "bureau_balance.csv", index=False)
    prev.to_csv(out / "previous_application.csv", index=False)
    print(f"Wrote {len(app):,} applicants, {len(bureau):,} bureau loans, "
          f"{len(bb):,} bureau months, {len(prev):,} previous applications to {out}/")
    print(f"Default rate: {app['TARGET'].mean():.2%}")


if __name__ == "__main__":
    main()
