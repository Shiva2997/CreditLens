"""Three models on the same features:
  - Logistic Regression: the transparent baseline banks and regulators trust
  - XGBoost: gradient-boosted trees, usually the most accurate on tabular data
  - Neural network (MLP): benchmark for the JD's "Neural Networks"
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

ID_COL, TARGET = "SK_ID_CURR", "TARGET"
# Protected attribute: kept out of the model, used only for the fairness check.
EXCLUDED = ["CODE_GENDER"]


def split_columns(df: pd.DataFrame):
    feats = [c for c in df.columns if c not in (ID_COL, TARGET, *EXCLUDED)]
    cat = [c for c in feats if df[c].dtype == object or str(df[c].dtype) in ("category", "string", "str")]
    num = [c for c in feats if c not in cat]
    return num, cat


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each numeric column to its 1st–99th percentile so a few huge incomes
    don't dominate a linear model."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def linear_preprocessor(num, cat):
    """For LR and the MLP: impute (with missing-flags), clip, scale, one-hot."""
    return ColumnTransformer([
        ("num", Pipeline([
            ("clip", Winsorizer()),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), num),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                     sparse_output=False)),
        ]), cat),
    ], verbose_feature_names_out=False)


def tree_preprocessor(num, cat):
    """For XGBoost: trees handle NaN and scale themselves; categories -> integer codes."""
    return ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), cat),
    ], verbose_feature_names_out=False)


def train_logistic(X_tr, y_tr, num, cat, C=0.1):
    model = Pipeline([
        ("prep", linear_preprocessor(num, cat)),
        ("clf", LogisticRegression(C=C, max_iter=3000)),
    ])
    return model.fit(X_tr, y_tr)


def train_xgboost(X_tr, y_tr, X_va, y_va, num, cat, seed=42):
    prep = tree_preprocessor(num, cat).fit(X_tr)
    clf = XGBClassifier(
        n_estimators=3000, learning_rate=0.03, max_depth=5, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0,
        eval_metric="auc", early_stopping_rounds=150, tree_method="hist",
        random_state=seed, n_jobs=-1,
    )
    # Early stopping on the validation set picks the number of trees, so the
    # test set is never used for any tuning decision.
    clf.fit(prep.transform(X_tr), y_tr, eval_set=[(prep.transform(X_va), y_va)], verbose=False)
    return Pipeline([("prep", prep), ("clf", clf)])


def train_mlp(X_tr, y_tr, X_va, y_va, num, cat, seed=42, max_epochs=60, patience=6):
    """Two hidden layers (64 -> 32, ReLU). Trained epoch by epoch, keeping the
    epoch with the best validation AUC. (sklearn's built-in early stopping uses
    accuracy, which is useless with only ~8% defaulters: predicting "no default"
    for everyone is already 92% accurate.)"""
    import copy
    from sklearn.metrics import roc_auc_score

    prep = linear_preprocessor(num, cat).fit(X_tr)
    Xt, Xv = prep.transform(X_tr), prep.transform(X_va)
    yt = np.asarray(y_tr)
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=512,
                        learning_rate_init=1e-3, random_state=seed)
    rng = np.random.default_rng(seed)
    best_auc, best_clf, bad_epochs = -1.0, None, 0
    for epoch in range(max_epochs):
        order = rng.permutation(len(Xt))
        clf.partial_fit(Xt[order], yt[order], classes=[0, 1])
        auc = roc_auc_score(y_va, clf.predict_proba(Xv)[:, 1])
        if auc > best_auc + 1e-4:
            best_auc, best_clf, bad_epochs = auc, copy.deepcopy(clf), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    best_clf.best_epoch_ = epoch + 1 - bad_epochs
    return Pipeline([("prep", prep), ("clf", best_clf)])


# ---------------------------------------------------------------------------
# Per-applicant contributions (used for reason codes)
# ---------------------------------------------------------------------------
def _original_name(feature: str, cat: list[str]) -> str:
    """Map 'NAME_INCOME_TYPE_Working' or 'missingindicator_X' back to the raw column."""
    if feature.startswith("missingindicator_"):
        return feature[len("missingindicator_"):]
    for c in sorted(cat, key=len, reverse=True):
        if feature.startswith(c + "_") or feature == c:
            return c
    return feature


def contributions(model: Pipeline, X: pd.DataFrame, cat: list[str]) -> pd.DataFrame:
    """Log-odds contribution of each original feature to each applicant's risk.
    Positive = pushes risk UP. Exact TreeSHAP for XGBoost, coefficient × value for LR."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())
    if isinstance(clf, XGBClassifier):
        import xgboost as xgb
        contrib = clf.get_booster().predict(xgb.DMatrix(Xt, feature_names=None), pred_contribs=True)[:, :-1]
    elif isinstance(clf, LogisticRegression):
        contrib = Xt * clf.coef_[0]  # features are standardized, so 0 = average applicant
    else:
        raise ValueError("Contributions only for LR and XGBoost (the explainable models).")
    df = pd.DataFrame(contrib, columns=names, index=X.index)
    return df.T.groupby([_original_name(n, cat) for n in names]).sum().T
