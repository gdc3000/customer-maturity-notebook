"""Power for B2B experiments: why the brand, not the user, is the unit.

When the admin configures a feature for the whole brand, users can't be
randomized one by one. Users in the same brand also behave alike (the
intraclass correlation), so a brand of 400 users carries far less information
than 400 independent users.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

ALPHA = 0.05
POWER = 0.80


def _power_from_se(delta, se, alpha=ALPHA):
    z = norm.ppf(1 - alpha / 2)
    return norm.cdf(np.abs(delta) / se - z) + norm.cdf(-np.abs(delta) / se - z)


def user_level_se(n_users: int, baseline: float) -> float:
    """Standard error of the difference in adoption with users split evenly."""
    var = baseline * (1 - baseline)
    return float(np.sqrt(var / (n_users / 2) * 2))


def brand_level_se(users_per_brand: np.ndarray, baseline: float, icc: float) -> float:
    """Standard error with brands split evenly and brand means weighted by precision."""
    var = baseline * (1 - baseline)
    var_mean = icc * var + (1 - icc) * var / users_per_brand
    total_precision = np.sum(1 / var_mean)
    # Half the precision in each arm.
    return float(np.sqrt(2 / (total_precision / 2)))


def mde(se: float, baseline: float, alpha=ALPHA, power=POWER) -> float:
    """Minimum detectable effect as a relative lift on the baseline."""
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se / baseline)


def power_curves(users: np.ndarray, baseline=0.20, icc=0.10, lifts=None) -> pd.DataFrame:
    lifts = np.linspace(0, 0.30, 61) if lifts is None else lifts
    se_user = user_level_se(int(users.sum()), baseline)
    se_brand = brand_level_se(users, baseline, icc)
    rows = []
    for lift in lifts:
        delta = baseline * lift
        rows.append({"lift": lift, "unit": "Users", "power": _power_from_se(delta, se_user)})
        rows.append({"lift": lift, "unit": "Brands", "power": _power_from_se(delta, se_brand)})
    return pd.DataFrame(rows)


def exclusion_funnel(users: np.ndarray, log_size: np.ndarray, baseline=0.20, icc=0.10, seed=7) -> pd.DataFrame:
    """MDE for a brand-level test as eligible brands drop out, one rule at a time.

    The shares are invented and typical of what a feature team runs into.
    """
    rng = np.random.default_rng(seed)
    n = len(users)
    keep = np.ones(n, dtype=bool)
    steps = [("All accounts", keep.copy())]

    # Only brands that license the feature can see it; larger brands license more.
    licensed = rng.random(n) < 1 / (1 + np.exp(-(-0.6 + 0.6 * (log_size - 6))))
    keep &= licensed
    steps.append(("License the feature", keep.copy()))

    # Account teams hold out their largest customers.
    cutoff = np.quantile(users, 0.90)
    keep &= users < cutoff
    steps.append(("Minus the largest 10%", keep.copy()))

    # Nobody experiments on an account that's mid-renewal.
    in_renewal = rng.random(n) < 120 / 365
    keep &= ~in_renewal
    steps.append(("Minus those in a renewal window", keep.copy()))

    # The admin has to opt in, and setup takes days.
    opted_in = rng.random(n) < 0.5
    keep &= opted_in
    steps.append(("Minus admins who don't opt in", keep.copy()))

    rows = []
    for label, mask in steps:
        se = brand_level_se(users[mask], baseline, icc)
        rows.append({"step": label, "brands": int(mask.sum()), "users": int(users[mask].sum()),
                     "mde": mde(se, baseline)})
    out = pd.DataFrame(rows)
    out.attrs["mde_users_all"] = mde(user_level_se(int(users.sum()), baseline), baseline)
    out.attrs["final_users"] = users[steps[-1][1]]
    return out
