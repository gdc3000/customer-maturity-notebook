"""Estimators for the gain study: does raising maturity raise renewal?

Every estimator targets the same quantity, the average effect of the gain on
cycle-2 renewal among the accounts that gained (the ATT), on the probability
scale. The within-account estimator uses all accounts and converts its slope
to the same scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

BASELINE = ["tenure", "log_size", "log_spend", "log_interactions", "score_1"]


def _design(df: pd.DataFrame, covs: list[str]) -> np.ndarray:
    if not covs:
        return np.ones((len(df), 1))
    x = df[covs].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(df)), x])


def _logit_predict(y, x_fit, x_pred):
    model = sm.GLM(y, x_fit, family=sm.families.Binomial()).fit()
    return model.predict(x_pred)


def propensity(df: pd.DataFrame, covs: list[str] = BASELINE) -> np.ndarray:
    x = _design(df, covs)
    e = _logit_predict(df.treated.to_numpy(), x, x)
    return np.clip(e, 0.01, 0.99)


def att_ipw(df, outcome="renewed_2", covs=BASELINE) -> float:
    """Weighting: reweight controls to look like the treated accounts."""
    e = propensity(df, covs)
    d = df.treated.to_numpy()
    y = df[outcome].to_numpy()
    w = e / (1 - e)
    return float(y[d == 1].mean() - np.sum(w[d == 0] * y[d == 0]) / np.sum(w[d == 0]))


def att_matching(df, outcome="renewed_2", covs=BASELINE, caliper_sd=0.2) -> float:
    """Matching: pair each treated account with the control closest in propensity."""
    e = propensity(df, covs)
    lp = np.log(e / (1 - e))
    d = df.treated.to_numpy()
    y = df[outcome].to_numpy()
    lp_t, lp_c = lp[d == 1], lp[d == 0]
    y_t, y_c = y[d == 1], y[d == 0]
    order = np.argsort(lp_c)
    lp_c_sorted = lp_c[order]
    idx = np.searchsorted(lp_c_sorted, lp_t)
    left = np.clip(idx - 1, 0, len(lp_c_sorted) - 1)
    right = np.clip(idx, 0, len(lp_c_sorted) - 1)
    pick = np.where(np.abs(lp_c_sorted[left] - lp_t) <= np.abs(lp_c_sorted[right] - lp_t), left, right)
    dist = np.abs(lp_c_sorted[pick] - lp_t)
    keep = dist <= caliper_sd * lp.std()
    return float(np.mean(y_t[keep] - y_c[order][pick][keep]))


def att_gcomp(df, outcome="renewed_2", covs=BASELINE) -> float:
    """G-computation: model renewal for controls, predict what treated accounts would have done."""
    d = df.treated.to_numpy()
    y = df[outcome].to_numpy()
    x = _design(df, covs)
    m1 = _logit_predict(y[d == 1], x[d == 1], x[d == 1])
    m0 = _logit_predict(y[d == 0], x[d == 0], x[d == 1])
    return float(np.mean(m1 - m0))


def att_aipw(df, outcome="renewed_2", covs=BASELINE) -> float:
    """Doubly robust: an outcome model corrected by weights, right if either model is right."""
    d = df.treated.to_numpy()
    y = df[outcome].to_numpy()
    x = _design(df, covs)
    e = propensity(df, covs)
    m0 = _logit_predict(y[d == 0], x[d == 0], x)
    resid = y - m0
    w = e / (1 - e)
    return float((np.sum(resid[d == 1]) - np.sum(w[d == 0] * resid[d == 0])) / np.sum(d == 1))


def difference_in_means(df, outcome="renewed_2") -> float:
    d = df.treated.to_numpy()
    y = df[outcome].to_numpy()
    return float(y[d == 1].mean() - y[d == 0].mean())


ESTIMATORS = {
    "Weighting": att_ipw,
    "Matching": att_matching,
    "Doubly robust": att_aipw,
    "G-computation": att_gcomp,
}


def within_account(sim: dict, study: pd.DataFrame) -> dict:
    """Compare each account with itself across two renewal cycles.

    A linear probability model with account and cycle fixed effects. With two
    cycles that is a regression of the change in renewal on the change in the
    observed score. The slope is scaled by the treated group's average score
    gain so it lands on the same scale as the ATT.
    """
    p = sim["panel"]
    c1 = p[p.cycle == 1].set_index("account_id")
    c2 = p[p.cycle == 2].set_index("account_id")
    dy = (c2.renewed - c1.renewed).to_numpy(dtype=float)
    dx = (c2.maturity_score - c1.maturity_score).to_numpy(dtype=float)
    fit = sm.OLS(dy, sm.add_constant(dx)).fit(cov_type="HC1")
    scale = study.loc[study.treated == 1, "score_change"].mean()
    est = fit.params[1] * scale
    se = fit.bse[1] * scale
    return {"estimate": float(est), "low": float(est - 1.96 * se), "high": float(est + 1.96 * se),
            "slope_per_point": float(fit.params[1])}


def bootstrap(df, fn, n_boot=200, seed=0, **kwargs) -> dict:
    rng = np.random.default_rng(seed)
    est = fn(df, **kwargs)
    draws = []
    n = len(df)
    for _ in range(n_boot):
        sample = df.iloc[rng.integers(0, n, n)]
        if sample.treated.nunique() < 2:
            continue
        draws.append(fn(sample, **kwargs))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": est, "low": float(lo), "high": float(hi)}


def shuffled_labels(df, fn=att_aipw, n_perm=200, seed=1) -> dict:
    """Shuffle who was treated and re-estimate. The answers should center on zero."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_perm):
        shuffled = df.copy()
        shuffled["treated"] = rng.permutation(df.treated.to_numpy())
        draws.append(fn(shuffled))
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(draws.mean()), "low": float(lo), "high": float(hi), "draws": draws}


def all_estimates(sim: dict, study: pd.DataFrame, n_boot=200) -> pd.DataFrame:
    """Every estimate in the slide-23 chart, with 95% intervals."""
    rows = []
    for name, fn in ESTIMATORS.items():
        r = bootstrap(study, fn, n_boot=n_boot)
        rows.append({"group": "Assume we measured the confounders", "method": name, **r})
    r = within_account(sim, study)
    rows.append({"group": "Assumes confounders don't change over time", "method": "Within-account",
                 **{k: r[k] for k in ("estimate", "low", "high")}})
    r = bootstrap(study, att_aipw, n_boot=n_boot, outcome="renewed_1")
    rows.append({"group": "Should be zero", "method": "Placebo outcome", **r})
    r = shuffled_labels(study)
    rows.append({"group": "Should be zero", "method": "Shuffled labels",
                 **{k: r[k] for k in ("estimate", "low", "high")}})
    return pd.DataFrame(rows)


# Adjustment ladder ---------------------------------------------------------

LADDER_STEPS = [
    ("No adjustment", []),
    ("Tenure", ["tenure"]),
    ("+ Size and spend", ["tenure", "log_size", "log_spend"]),
    ("+ Consumption", ["tenure", "log_size", "log_spend", "log_interactions"]),
    ("+ Starting maturity", ["tenure", "log_size", "log_spend", "log_interactions", "score_1"]),
]


def levels_ame(sim: dict, covs: list[str], cycle: int = 2) -> float:
    """Compare levels: how much more often do accounts with a 10-point-higher score renew?"""
    p = sim["panel"]
    c = p[p.cycle == cycle].copy()
    c = c.rename(columns={"log_interactions": "log_interactions"})
    cols = ["maturity_score"] + covs
    x = np.column_stack([np.ones(len(c)), c[cols].to_numpy(dtype=float)])
    x_up = x.copy()
    x_up[:, 1] += 10
    model = sm.GLM(c.renewed.to_numpy(), x, family=sm.families.Binomial()).fit()
    return float(np.mean(model.predict(x_up) - model.predict(x)))


def adjustment_ladder(sim: dict, study: pd.DataFrame, truth_levels: float, truth_changes: float) -> pd.DataFrame:
    rows = []
    for label, covs in LADDER_STEPS:
        if label != "+ Starting maturity":
            lv = levels_ame(sim, covs)
            rows.append({"step": label, "comparison": "Levels", "estimate": lv,
                         "share_of_truth": lv / truth_levels})
        ch = difference_in_means(study) if not covs else att_gcomp(study, covs=covs)
        rows.append({"step": label, "comparison": "Changes", "estimate": ch,
                     "share_of_truth": ch / truth_changes})
    return pd.DataFrame(rows)
