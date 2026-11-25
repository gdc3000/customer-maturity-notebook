"""Illustrative series for slides that show a shape, not an estimate.

These are drawn by hand from simple formulas. They carry no data and the
charts that use them hide their axis values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def failed_launch(seed: int = 3, days: int = 84, launch: int = 28, revert: int = 56) -> pd.DataFrame:
    """Daily use of a feature in an A/B test where the new design hurt use."""
    rng = np.random.default_rng(seed)
    d = np.arange(days)
    weekday = np.where(d % 7 >= 5, 0.55, 1.0)  # B2B: weekends are quiet
    base = 100 * weekday * (1 + 0.002 * d)
    control = base * (1 + rng.normal(0, 0.025, days))
    hit = np.clip((d - launch) / 4, 0, 1) * 0.18  # use falls over a few days
    hit = np.where(d >= revert, hit * np.exp(-(d - revert) / 2), hit)
    treatment = base * (1 - hit) * (1 + rng.normal(0, 0.025, days))
    return pd.DataFrame({"day": d, "control": control, "treatment": treatment,
                         "launch": launch, "revert": revert})


def leading_indicator(seed: int = 5, quarters: int = 20, lag: int = 3) -> pd.DataFrame:
    """Quarterly maturity and renewal, where maturity turns first."""
    rng = np.random.default_rng(seed)
    q = np.arange(1, quarters + 1)
    trough = 8

    def dip(center):
        return -6 * np.exp(-0.5 * ((q - center) / 1.3) ** 2)

    maturity = 100 + 0.5 * q + dip(trough) + rng.normal(0, 0.25, len(q))
    renewal = 100 + 0.3 * q + 0.7 * dip(trough + lag) + rng.normal(0, 0.2, len(q))
    out = pd.DataFrame({"quarter": q, "maturity": maturity, "renewal": renewal})
    out["maturity"] = 100 * out.maturity / out.maturity.iloc[0]
    out["renewal"] = 100 * out.renewal / out.renewal.iloc[0]
    return out
