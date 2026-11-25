"""Prediction: which usage tells you an account will renew?

Phase 1 models renewal on many usage features. Phase 2 asks whether detailed
usage adds anything once tenure, size, spend, and consumption are known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .simulate import CAPABILITIES, capability_column, capability_columns, tail_columns

CONTROLS = ["tenure", "log_size", "log_spend", "log_interactions"]


def capability_odds_ratios(panel: pd.DataFrame, cycle: int = 1) -> pd.DataFrame:
    """Adjusted odds ratio for each capability, one capability at a time.

    Each row compares the odds of renewing for accounts that use a capability
    against accounts that don't, holding tenure, size, and consumption fixed.
    These are associations, not effects.
    """
    c = panel[panel.cycle == cycle].copy()
    c["high_mau"] = (np.log(c.mau) >= np.log(c.mau).median()).astype(int)
    adjust = ["tenure", "log_size", "log_interactions"]
    rows = []
    features = [(capability_column(n), n, p) for p, caps in CAPABILITIES.items() for n, _, _ in caps]
    features.append(("high_mau", "High MAU (top half)", "MAU"))
    for col, label, pillar in features:
        x = sm.add_constant(c[[col] + adjust].astype(float))
        fit = sm.GLM(c.renewed, x, family=sm.families.Binomial()).fit()
        b, se = fit.params[col], fit.bse[col]
        rows.append({
            "feature": label, "pillar": pillar, "odds_ratio": np.exp(b),
            "low": np.exp(b - 1.96 * se), "high": np.exp(b + 1.96 * se),
            "share_using": c[col].mean(),
        })
    return pd.DataFrame(rows).sort_values("odds_ratio", ascending=False, ignore_index=True)


def _split(panel: pd.DataFrame):
    train = panel[panel.cycle <= 2]
    test = panel[panel.cycle == 3]
    return train, test


def feature_sets(panel: pd.DataFrame) -> dict[str, list[str]]:
    p = panel.assign(log_mau=np.log(panel.mau))
    return {
        "Controls only": CONTROLS,
        "MAU + controls": CONTROLS + ["log_mau"],
        "Maturity score + controls": CONTROLS + ["maturity_score"],
        "Detailed usage + controls": CONTROLS + ["log_mau"] + capability_columns(),
    }


def auc_comparison(panel: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Test-set AUC for each feature set, trained on cycles 1-2 and tested on cycle 3."""
    p = panel.assign(log_mau=np.log(panel.mau))
    train, test = _split(p)
    rng = np.random.default_rng(seed)
    rows = []
    for name, cols in feature_sets(panel).items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(train[cols], train.renewed)
        score = model.predict_proba(test[cols])[:, 1]
        y = test.renewed.to_numpy()
        auc = roc_auc_score(y, score)
        draws = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            draws.append(roc_auc_score(y[i], score[i]))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"model": name, "auc": auc, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def auc_lift(panel: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """AUC each feature set adds over the controls, with a paired bootstrap.

    Each bootstrap draw resamples the test year once and scores every model on
    the same draw, so the interval is for the difference itself.
    """
    p = panel.assign(log_mau=np.log(panel.mau))
    train, test = _split(p)
    y = test.renewed.to_numpy()
    scores = {}
    for name, cols in feature_sets(panel).items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(train[cols], train.renewed)
        scores[name] = model.predict_proba(test[cols])[:, 1]
    base = "Controls only"
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows = []
    for name, sc in scores.items():
        if name == base:
            continue
        lift = roc_auc_score(y, sc) - roc_auc_score(y, scores[base])
        draws = [roc_auc_score(y[i], sc[i]) - roc_auc_score(y[i], scores[base][i]) for i in idx]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"model": name.replace(" + controls", ""), "lift": lift, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def forest_vs_logistic(panel: pd.DataFrame, seed: int = 0) -> dict:
    """A random forest on every feature against a logistic model on capabilities.

    Returns test AUCs, the logistic model's confusion matrix at a 0.5 cutoff,
    and its precision-recall curve for non-renewal.
    """
    p = panel.assign(log_mau=np.log(panel.mau))
    train, test = _split(p)
    all_features = CONTROLS + ["log_mau"] + capability_columns() + tail_columns(p)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=seed)
    rf.fit(train[all_features], train.renewed)
    rf_score = rf.predict_proba(test[all_features])[:, 1]

    cols = CONTROLS + ["log_mau"] + capability_columns()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(train[cols], train.renewed)
    lr_score = lr.predict_proba(test[cols])[:, 1]

    y = test.renewed.to_numpy()
    pred = (lr_score >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    # Precision-recall for the class we care about: accounts that don't renew.
    precision, recall, _ = precision_recall_curve(1 - y, 1 - lr_score)
    return {
        "n_features_rf": len(all_features),
        "auc_rf": roc_auc_score(y, rf_score),
        "auc_logistic": roc_auc_score(y, lr_score),
        "confusion": pd.DataFrame(cm, index=["Didn't renew", "Renewed"],
                                  columns=["Predicted: didn't renew", "Predicted: renewed"]),
        "base_rate_renew": y.mean(),
        "precision": precision,
        "recall": recall,
        "lr_score": lr_score,
        "y": y,
    }
