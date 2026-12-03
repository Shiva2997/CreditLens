"""CreditLens dashboard.   Run:  streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from creditlens import business, scorecard
from creditlens.explain_llm import llm_explanation

ART = Path("artifacts")
st.set_page_config(page_title="CreditLens", layout="wide")


@st.cache_data
def load():
    info = json.loads((ART / "run_info.json").read_text())
    return {
        "info": info,
        "comparison": pd.read_csv(ART / "model_comparison.csv"),
        "deciles": pd.read_csv(ART / "decile_table.csv"),
        "tests": pd.read_csv(ART / "hypothesis_tests.csv"),
        "importance": pd.read_csv(ART / "feature_importance.csv", index_col=0).iloc[:, 0],
        "coefs": pd.read_csv(ART / "lr_coefficients.csv"),
        "scored": pd.read_csv(ART / "test_scored.csv.gz"),
        "card": (ART / "model_card.md").read_text(encoding="utf-8"),
    }


if not (ART / "run_info.json").exists():
    st.error("No artifacts found. Run `python train.py --data-dir <folder>` first.")
    st.stop()

d = load()
info, scored = d["info"], d["scored"]

st.title("CreditLens — Explainable Credit Default Risk")
st.caption(f"Champion model: **{info['champion']}** · trained {info['trained_at']} · "
           f"{info['n_rows']:,} applicants · {info['n_features']} features")
if info.get("synthetic_data"):
    st.warning("These results come from **synthetic sample data** used to test the pipeline. "
               "Re-run `train.py` on the Kaggle Home Credit data for real results.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Model performance", "Risk drivers", "Cut-off simulator", "Applicant lookup", "Governance"])

# --- 1. Model performance ----------------------------------------------------
with tab1:
    champ = d["comparison"].set_index("Model").loc[info["champion"]]
    c = st.columns(4)
    c[0].metric("AUC", f"{champ['AUC']:.3f}")
    c[1].metric("Gini", f"{champ['Gini']:.3f}")
    c[2].metric("KS", f"{champ['KS']:.3f}")
    c[3].metric("Default rate", f"{info['default_rate']:.2%}")
    st.subheader("Model comparison (held-out test set)")
    st.dataframe(d["comparison"], hide_index=True, width="stretch")
    st.caption("AUC/Gini/KS: higher is better (ranking power). Brier: lower is better (calibration).")
    st.image(str(ART / "roc_ks.png"))
    st.subheader("Decile table — riskiest 10% first")
    dt = d["deciles"].copy()
    st.dataframe(dt.style.format({"avg_pd": "{:.3f}", "min_pd": "{:.3f}", "default_rate": "{:.1%}",
                                  "cum_capture": "{:.1%}", "lift": "{:.2f}"}),
                 hide_index=True, width="stretch")
    top = dt.iloc[0]
    st.info(f"The riskiest 10% of applicants contain **{top['cum_capture']:.0%}** of all defaulters "
            f"({top['lift']:.1f}× the average default rate).")

# --- 2. Risk drivers -----------------------------------------------------------
with tab2:
    st.subheader("Hypothesis tests (training data, Bonferroni-adjusted)")
    t = d["tests"][["hypothesis", "test", "p_value", "p_adjusted", "effect_size", "effect_name", "detail", "conclusion"]]
    st.dataframe(t.style.format({"p_value": "{:.2e}", "p_adjusted": "{:.2e}", "effect_size": "{:.3f}"}),
                 hide_index=True, width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"What drives the {info['champion']} model")
        st.image(str(ART / "feature_importance.png"))
    with col2:
        st.subheader("Logistic Regression — largest coefficients")
        st.caption("Features are standardized, so coefficients are comparable. Positive = higher risk.")
        st.dataframe(d["coefs"].head(15), hide_index=True, width="stretch")

# --- 3. Cut-off simulator ------------------------------------------------------
with tab3:
    st.subheader("What happens if we approve the lowest-risk X% of applicants?")
    c = st.columns(3)
    margin = c[0].slider("Margin on a good loan (% of loan)", 2, 30, 10) / 100
    lgd = c[1].slider("Loss given default (% of loan)", 10, 100, 60) / 100
    rate = c[2].slider("Approval rate", 0.40, 1.00, 0.80, 0.01)
    rates = np.round(np.arange(0.40, 1.0001, 0.01), 2)
    tbl = business.cutoff_table(scored["TARGET"], scored["pd"], scored["AMT_CREDIT"], margin, lgd, rates)
    best = business.best_cutoff(tbl)
    row = tbl.iloc[(tbl["approval_rate"] - rate).abs().argmin()]
    c = st.columns(4)
    c[0].metric("Bad rate among approved", f"{row['bad_rate']:.2%}",
                f"{row['bad_rate'] - info['default_rate']:+.2%} vs approve-all", delta_color="inverse")
    c[1].metric("Defaults avoided", f"{row['defaults_avoided_pct']:.0%}")
    c[2].metric("Profit vs approving everyone", f"{row['profit_vs_approve_all']/1e6:+,.1f} M")
    c[3].metric("Score cut-off", f"≥ {int(scorecard.pd_to_score([row['max_pd_approved']])[0])}")
    st.success(f"Profit-maximizing approval rate under these assumptions: **{best['approval_rate']:.0%}** "
               f"(bad rate {best['bad_rate']:.2%}).")
    chart = tbl.set_index("approval_rate")[["expected_profit"]] / 1e6
    st.line_chart(chart, x_label="Approval rate", y_label="Expected profit (millions)")
    st.line_chart(tbl.set_index("approval_rate")[["bad_rate"]], x_label="Approval rate", y_label="Bad rate")

    st.subheader("Fairness check at this cut-off")
    approved = scored["pd"] <= row["max_pd_approved"]
    age_band = pd.cut(scored["AGE_YEARS"], [0, 25, 35, 45, 55, 120],
                      labels=["<25", "25–34", "35–44", "45–54", "55+"]).astype(str)
    f1, f2 = st.columns(2)
    f1.markdown("**By gender** (not a model input)")
    f1.dataframe(business.fairness_table(scored["CODE_GENDER"], approved.to_numpy()), hide_index=True)
    f2.markdown("**By age band**")
    f2.dataframe(business.fairness_table(age_band, approved.to_numpy()), hide_index=True)
    st.caption("Four-fifths rule: a group approved at less than 0.8× the best-treated group should be reviewed.")

# --- 4. Applicant lookup -------------------------------------------------------
with tab4:
    st.subheader("Score one applicant")
    c = st.columns([2, 1])
    pick = c[1].radio("Show", ["Riskiest", "Random", "Safest"], horizontal=True)
    pool = scored.sort_values("pd", ascending=(pick == "Safest"))
    ids = pool["SK_ID_CURR"].head(200).tolist() if pick != "Random" else \
        scored["SK_ID_CURR"].sample(200, random_state=1).tolist()
    sid = c[0].selectbox("Applicant ID (test set)", ids)
    a = scored.set_index("SK_ID_CURR").loc[sid]
    reasons = json.loads(a["reasons"])
    cutoff_pd = info["recommended_cutoff"]["max_pd_approved"]
    decision = "Approve" if a["pd"] <= cutoff_pd else "Decline"

    c = st.columns(4)
    c[0].metric("Credit score", int(a["score"]), a["band"], delta_color="off")
    c[1].metric("Probability of default", f"{a['pd']:.1%}")
    c[2].metric("Decision (recommended cut-off)", decision)
    c[3].metric("Actual outcome", "Defaulted" if a["TARGET"] == 1 else "Repaid")
    st.markdown("**Top reasons this applicant's risk is higher than average**")
    if reasons:
        st.dataframe(pd.DataFrame(reasons)[["label", "value", "impact"]]
                     .rename(columns={"label": "Factor", "value": "Applicant's value", "impact": "Impact (log-odds)"}),
                     hide_index=True)
    else:
        st.write("No factor pushed this applicant's risk up.")
    if st.button("Explain this decision in plain English"):
        text, source = llm_explanation(int(a["score"]), a["band"], decision, reasons)
        st.info(text)
        st.caption("Written by Gemini from the reason codes." if source == "gemini"
                   else "Template explanation (set GEMINI_API_KEY to use Gemini).")
    with st.expander("Applicant details"):
        st.json({k: (None if pd.isna(v) else v) for k, v in a.drop(["reasons"]).to_dict().items()})

# --- 5. Governance -------------------------------------------------------------
with tab5:
    psi_val = info["psi_train_vs_test"]
    status = "Stable" if psi_val < 0.1 else ("Watch" if psi_val < 0.25 else "Review model")
    c = st.columns(3)
    c[0].metric("PSI (train vs test scores)", f"{psi_val:.4f}", status, delta_color="off")
    c[1].metric("Lowest approval ratio — gender", f"{info['fairness_min_ratio']['gender']:.2f}")
    c[2].metric("Lowest approval ratio — age band", f"{info['fairness_min_ratio']['age band']:.2f}")
    st.markdown(d["card"])
