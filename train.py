"""CreditLens training pipeline.

    python train.py --data-dir data/home-credit          # real Kaggle data
    python train.py --data-dir data/sample               # synthetic test data
    python train.py --data-dir data/home-credit --sample-frac 0.3   # faster run

Writes everything the dashboard needs to artifacts/.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from creditlens import business, metrics, models, scorecard, stats_tests  # noqa: E402
from creditlens.features import build_dataset  # noqa: E402

SEED = 42


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def maybe_mlflow(params, results):
    """Log to MLflow if it is installed; skip quietly otherwise."""
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_experiment("creditlens")
    for name, res in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(params)
            mlflow.log_metrics({f"test_{k}": v for k, v in res["test"].items()})
            mlflow.log_metrics({f"valid_{k}": v for k, v in res["valid"].items()})


def plot_roc_ks(y, preds: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend()
    # KS chart for the champion (first entry)
    name, p = next(iter(preds.items()))
    order = np.argsort(-np.asarray(p))
    ys = np.asarray(y)[order]
    cum_bad = np.cumsum(ys) / ys.sum()
    cum_good = np.cumsum(1 - ys) / (1 - ys).sum()
    x = np.arange(1, len(ys) + 1) / len(ys)
    i = np.argmax(cum_bad - cum_good)
    axes[1].plot(x, cum_bad, label="Defaulters")
    axes[1].plot(x, cum_good, label="Non-defaulters")
    axes[1].vlines(x[i], cum_good[i], cum_bad[i], colors="k", linestyles=":", label=f"KS = {cum_bad[i]-cum_good[i]:.3f}")
    axes[1].set(title=f"KS chart — {name}", xlabel="Share of applicants (riskiest first)", ylabel="Cumulative share")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_importance(imp: pd.Series, out: Path, top=15):
    top_imp = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([scorecard.label(f) for f in top_imp.index], top_imp.values)
    ax.set(title="What drives the model (mean |SHAP|, test set)", xlabel="Average impact on log-odds of default")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def write_model_card(out: Path, info: dict, comparison: pd.DataFrame, best: pd.Series, psi_val: float,
                     fairness: dict):
    md = [
        "# Model card — CreditLens default-risk model", "",
        f"*Generated {info['trained_at']} from `{info['data_dir']}`*", "",
        "## Purpose",
        "Estimate each applicant's probability of default (PD) on a consumer loan, convert it to a "
        "300–900 score with reason codes, and support the approve/decline cut-off decision.", "",
        "## Data",
        f"- {info['n_rows']:,} applicants, default rate {info['default_rate']:.2%}",
        f"- {info['n_features']} features from application, credit bureau and previous-application tables",
        "- Split: 70% train / 15% validation (early stopping, model choice) / 15% test (final numbers only), stratified on the target",
        "- `CODE_GENDER` is excluded from the model and used only for the fairness check", "",
        "## Performance (test set)", "", comparison.to_markdown(index=False), "",
        f"Champion: **{info['champion']}**, chosen on validation AUC among the explainable models (LR, XGBoost).", "",
        "## Recommended cut-off",
        f"Approve the lowest-risk **{best['approval_rate']:.0%}** of applicants (PD ≤ {best['max_pd_approved']:.3f}). "
        f"Bad rate among approved: {best['bad_rate']:.2%} vs {info['default_rate']:.2%} if everyone were approved. "
        "Profit assumptions: 10% margin on good loans, 60% loss given default — adjust in the dashboard.", "",
        "## Monitoring & fairness",
        f"- PSI between train and test scores: {psi_val:.4f} (< 0.1 = stable)",
        *[f"- Approval-rate ratio by {k}: lowest group = {v:.2f} × highest group (four-fifths rule threshold 0.8)"
          for k, v in fairness.items()], "",
        "## Limitations",
        "- The data has no application dates, so the split is random, not out-of-time; a real deployment would validate on a later period.",
        "- Profit figures use simplified assumptions, not actual pricing or recovery data.",
        "- Reason codes explain the model, not causation.",
    ]
    out.write_text("\n".join(md), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/home-credit")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--sample-frac", type=float, default=None)
    ap.add_argument("--skip-mlp", action="store_true", help="skip the neural network (faster)")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Data --------------------------------------------------------------
    log(f"Building features from {args.data_dir} ...")
    df = build_dataset(args.data_dir, args.sample_frac, SEED)
    log(f"{len(df):,} applicants, {df.shape[1]-2} features, default rate {df['TARGET'].mean():.2%}")

    # 2. Hypothesis tests (on the training portion only, to keep test data untouched)
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["TARGET"], random_state=SEED)
    valid_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["TARGET"], random_state=SEED)
    log("Running hypothesis tests ...")
    stats_tests.run_all(train_df).to_csv(out / "hypothesis_tests.csv", index=False)

    num, cat = models.split_columns(df)
    feats = num + cat
    X_tr, y_tr = train_df[feats], train_df["TARGET"]
    X_va, y_va = valid_df[feats], valid_df["TARGET"]
    X_te, y_te = test_df[feats], test_df["TARGET"]

    # 3. Models ------------------------------------------------------------
    trained = {}
    log("Training Logistic Regression ...")
    trained["Logistic Regression"] = models.train_logistic(X_tr, y_tr, num, cat)
    log("Training XGBoost ...")
    trained["XGBoost"] = models.train_xgboost(X_tr, y_tr, X_va, y_va, num, cat, SEED)
    log(f"  best number of trees: {trained['XGBoost'].named_steps['clf'].best_iteration + 1}")
    if not args.skip_mlp:
        log("Training neural network (MLP) ...")
        trained["Neural Network (MLP)"] = models.train_mlp(X_tr, y_tr, X_va, y_va, num, cat, SEED)
        log(f"  best epoch: {trained['Neural Network (MLP)'].named_steps['clf'].best_epoch_}")

    results, test_preds = {}, {}
    for name, m in trained.items():
        p_va, p_te = m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
        results[name] = {"valid": metrics.evaluate(y_va, p_va), "test": metrics.evaluate(y_te, p_te)}
        test_preds[name] = p_te
        joblib.dump(m, out / "models" / f"{name.split(' (')[0].lower().replace(' ', '_')}.joblib")
        log(f"  {name:22s} test AUC {results[name]['test']['AUC']:.4f}  KS {results[name]['test']['KS']:.4f}")

    # Champion = best validation AUC among the explainable models.
    champion = max(["Logistic Regression", "XGBoost"], key=lambda k: results[k]["valid"]["AUC"])
    log(f"Champion: {champion}")
    comparison = pd.DataFrame([{"Model": k, **v["test"]} for k, v in results.items()])
    comparison.to_csv(out / "model_comparison.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    maybe_mlflow({"seed": SEED, "n_rows": len(df)}, results)

    p_champ = test_preds[champion]
    metrics.decile_table(y_te, p_champ).to_csv(out / "decile_table.csv", index=False)
    plot_roc_ks(y_te, {champion: p_champ, **{k: v for k, v in test_preds.items() if k != champion}},
                out / "roc_ks.png")

    # 4. Explainability ----------------------------------------------------
    log("Computing reason codes ...")
    contrib = models.contributions(trained[champion], X_te, cat)
    importance = contrib.abs().mean().sort_values(ascending=False)
    importance.rename("mean_abs_contribution").to_csv(out / "feature_importance.csv")
    plot_importance(importance, out / "feature_importance.png")
    reasons = scorecard.reason_codes(contrib, X_te)

    lr = trained["Logistic Regression"]
    pd.DataFrame({"feature": lr.named_steps["prep"].get_feature_names_out(),
                  "coefficient": lr.named_steps["clf"].coef_[0]}) \
        .sort_values("coefficient", key=np.abs, ascending=False) \
        .to_csv(out / "lr_coefficients.csv", index=False)

    # 5. Scores, cut-offs, fairness, stability -----------------------------
    scores = scorecard.pd_to_score(p_champ)
    cut = business.cutoff_table(y_te, p_champ, test_df["AMT_CREDIT"])
    cut.to_csv(out / "cutoff_table.csv", index=False)
    best = business.best_cutoff(cut)
    approved = p_champ <= best["max_pd_approved"]

    fairness_summary = {}
    age_band = pd.cut(test_df["AGE_YEARS"], [0, 25, 35, 45, 55, 120],
                      labels=["<25", "25–34", "35–44", "45–54", "55+"]).astype(str)
    for key, grp in {"gender": test_df["CODE_GENDER"], "age band": age_band}.items():
        ft = business.fairness_table(grp, approved)
        ft.to_csv(out / f"fairness_{key.replace(' ', '_')}.csv", index=False)
        fairness_summary[key] = float(ft["ratio_to_highest"].min())

    p_train = trained[champion].predict_proba(X_tr)[:, 1]
    psi_val = metrics.psi(p_train, p_champ)

    # 6. Scored test set for the dashboard ---------------------------------
    keep = ["SK_ID_CURR", "TARGET", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AGE_YEARS",
            "YEARS_EMPLOYED", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "CODE_GENDER",
            "CREDIT_INCOME_RATIO", "EXT_SOURCE_MEAN", "BUREAU_N_LOANS", "BUREAU_N_ACTIVE",
            "BUREAU_ACTIVE_UTILIZATION", "PREV_REFUSAL_RATE"]
    scored = test_df[[c for c in keep if c in test_df]].copy()
    for name, p in test_preds.items():
        scored[f"pd_{name.split(' (')[0].lower().replace(' ', '_')}"] = p
    scored["pd"] = p_champ
    scored["score"] = scores
    scored["band"] = [scorecard.band(s) for s in scores]
    scored["reasons"] = [json.dumps(r) for r in reasons.loc[test_df.index, "reasons"]]
    scored.to_csv(out / "test_scored.csv.gz", index=False)

    info = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_dir": args.data_dir,
        "synthetic_data": "sample" in str(args.data_dir).lower(),
        "n_rows": int(len(df)), "n_features": len(feats),
        "default_rate": float(df["TARGET"].mean()),
        "split": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
        "champion": champion, "psi_train_vs_test": psi_val,
        "recommended_cutoff": {k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v)
                               for k, v in best.items()},
        "fairness_min_ratio": fairness_summary,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    write_model_card(out / "model_card.md", info, comparison, best, psi_val, fairness_summary)
    log(f"Done in {info['runtime_sec']}s. Recommended: approve {best['approval_rate']:.0%}, "
        f"bad rate {best['bad_rate']:.2%} (vs {info['default_rate']:.2%}). Artifacts in {out}/")


if __name__ == "__main__":
    main()
