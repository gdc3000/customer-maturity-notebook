"""Simulated B2B accounts for the customer maturity notebook.

Nothing here comes from real company data. Every parameter is invented and
chosen so the methods in the notebook behave the way they do in practice:
tenure drives both usage and renewal, accounts that gain maturity start from a
lower base, the maturity score is measured with error, and maturity has a
planted causal effect on renewal that the notebook tries to recover.

The panel has three annual renewal cycles (t = 1, 2, 3). An account that
doesn't renew in one cycle stays in the panel for the next, as a brand with
several licenses would when one of them lapses. Real data often loses an
account when it churns. `survivors_only()` drops the accounts that churned at
the first renewal, so the notebook can show which methods survive attrition.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

# Capabilities by pillar: (name, difficulty on the 0-100 maturity scale,
# discrimination). An account adopts a capability once its true maturity passes
# the capability's difficulty, with some noise. Higher discrimination means the
# capability tracks maturity more closely.
CAPABILITIES: dict[str, list[tuple[str, float, float]]] = {
    "Listen": [
        ("Multi-channel distribution", 15, 0.8),
        ("Recurring surveys", 30, 1.2),
        ("Contact directory", 38, 0.8),
        ("Always-on feedback", 50, 1.7),
        ("Panels and quotas", 66, 0.6),
        ("Offline collection", 80, 0.5),
    ],
    "Understand": [
        ("Shared dashboards", 28, 1.0),
        ("Role-based reporting", 45, 1.0),
        ("Text analysis", 55, 1.0),
        ("Driver analysis", 60, 0.9),
        ("Benchmarks", 70, 0.6),
        ("Statistical testing", 75, 0.7),
    ],
    "Act": [
        ("Alerts to owners", 42, 1.4),
        ("Closed-loop follow-up", 50, 1.7),
        ("Action plans", 55, 1.5),
        ("Follow-up surveys", 60, 1.1),
        ("Workflow automation", 65, 1.3),
        ("CRM integration", 72, 1.0),
    ],
}

CAPABILITY_PILLAR = {name: p for p, caps in CAPABILITIES.items() for name, _, _ in caps}


def capability_column(name: str) -> str:
    return "cap_" + name.lower().replace(" ", "_").replace("-", "_")


@dataclass(frozen=True)
class Scenario:
    """Knobs for the data-generating process.

    The defaults are the base scenario: every confounder is measured.
    """

    name: str = "base"
    n_accounts: int = 5_000
    seed: int = 2026

    # Planted causal effect: log-odds of renewal per 10 points of true maturity.
    beta_maturity: float = 0.30

    # Renewal model (log-odds).
    renewal_intercept: float = 1.55
    beta_tenure: float = 0.12  # per year as a customer
    beta_size: float = 0.25  # per log unit of company size
    beta_consumption: float = 0.30  # per log unit of interactions
    beta_spend: float = 0.05

    # Who gains maturity during a year (log-odds of a gain event).
    gain_intercept: float = -0.75
    gain_per_maturity: float = -0.018  # per point of starting maturity: room to grow
    gain_per_tenure: float = -0.09  # newer accounts get onboarding pushes
    gain_size_mean: float = 14.0
    gain_size_sd: float = 4.0
    drift_sd: float = 2.0

    # Measurement error in the observed score.
    score_error_stable_sd: float = 3.0  # a wrong license mapping that persists
    score_error_yearly_sd: float = 1.0  # events missed this year

    # Failure case 1: an unmeasured stable trait (an executive champion) that
    # makes gains more likely and renewal more likely, every cycle.
    champion_on_gain: float = 0.0
    champion_on_renewal: float = 0.0

    # Failure case 2: an unmeasured shock in cycle 1 (a rough year). It lowers
    # cycle-1 renewal and prompts a Customer Success push that produces a gain,
    # then fades, so cycle-2 renewal bounces back on its own.
    shock_on_cycle1_renewal: float = 0.0
    shock_on_gain: float = 0.0

    def with_(self, **changes) -> "Scenario":
        return replace(self, **changes)


BASE = Scenario()
STABLE_CONFOUNDER = BASE.with_(name="stable", champion_on_gain=0.9, champion_on_renewal=0.6)
BOUNCE_BACK = BASE.with_(name="bounce_back", shock_on_cycle1_renewal=-1.0, shock_on_gain=0.9)
# A milder version of the same trait: big enough to bias the adjusted
# estimators, small enough that the placebo check can miss it.
MILD_TRAIT = BASE.with_(name="mild_trait", champion_on_gain=0.5, champion_on_renewal=0.25)
# Bonus trap: a noisy score plus a threshold treatment. Accounts whose cycle-1
# score was low by chance look like gainers, so adjusted comparisons overshoot.
NOISY_SCORE = BASE.with_(name="noisy_score", score_error_yearly_sd=5.0)
# A hidden trait that raises renewal and nothing else. On the full panel it
# fools nothing. With survivors_only(), it tests whether dropping the accounts
# that churned selects on the trait.
RENEWAL_TRAIT = BASE.with_(name="renewal_trait", champion_on_renewal=0.6)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def renewal_logit(s: Scenario, maturity, tenure, log_size, log_consumption, log_spend, champion, shock):
    return (
        s.renewal_intercept
        + s.beta_maturity * (maturity - 50) / 10
        + s.beta_tenure * (tenure - 4)
        + s.beta_size * (log_size - 6)
        + s.beta_consumption * (log_consumption - 8)
        + s.beta_spend * (log_spend - 4)
        + s.champion_on_renewal * champion
        + shock
    )


def simulate(s: Scenario = BASE) -> dict[str, pd.DataFrame]:
    """Simulate accounts and return the account table and the long panel.

    Returns a dict with:
      accounts: one row per account, stable traits and the year-2 gain flags
      panel: one row per account and cycle, with observed features and renewal
      truth: the planted quantities the notebook checks estimates against
    """
    rng = np.random.default_rng(s.seed)
    n = s.n_accounts
    T = 3

    # Stable traits.
    tenure1 = np.clip(0.5 + rng.gamma(2.0, 2.0, n), 0.5, 14)
    log_size = rng.normal(6.0, 1.1, n)  # log of company size
    users = np.maximum(5, np.round(np.exp(log_size - 2.2))).astype(int)  # licensed users
    champion = rng.normal(0, 1, n)  # unmeasured
    shock = rng.normal(0, 1, n)  # unmeasured, cycle 1 only
    consumption_trait = rng.normal(0, 0.6, n)
    score_error_stable = rng.normal(0, s.score_error_stable_sd, n)

    # True maturity in cycle 1: older and larger accounts are further along.
    z = -0.2 + 0.18 * (tenure1 - 4) + 0.35 * (log_size - 6) + rng.normal(0, 0.7, n)
    maturity = np.zeros((n, T))
    maturity[:, 0] = 100 * _sigmoid(z)

    # Gain events between cycles. Accounts with room to grow and newer accounts
    # are likelier to gain.
    gain_event = np.zeros((n, T), dtype=int)  # gain_event[:, t] = gain during the year before cycle t
    gain_amount = np.zeros((n, T))
    for t in range(1, T):
        tenure_prev = tenure1 + (t - 1)
        logit_gain = (
            s.gain_intercept
            + s.gain_per_maturity * (maturity[:, t - 1] - 50)
            + s.gain_per_tenure * (tenure_prev - 4)
            + s.champion_on_gain * champion
            + (s.shock_on_gain * shock if t == 1 else 0.0)
        )
        g = rng.random(n) < _sigmoid(logit_gain)
        amount = np.where(g, np.maximum(4, rng.normal(s.gain_size_mean, s.gain_size_sd, n)), 0.0)
        drift = rng.normal(0, s.drift_sd, n)
        gain_event[:, t] = g
        gain_amount[:, t] = amount
        maturity[:, t] = np.clip(maturity[:, t - 1] + amount + drift, 0, 100)

    # Observed score: true maturity plus a stable mapping error and yearly noise.
    score = np.clip(
        maturity + score_error_stable[:, None] + rng.normal(0, s.score_error_yearly_sd, (n, T)), 0, 100
    )

    # Consumption (interactions run) depends on size and tenure, not on maturity.
    tenure = tenure1[:, None] + np.arange(T)[None, :]
    log_consumption = (
        8.0 + 1.0 * (log_size[:, None] - 6) + 0.05 * (tenure - 4) + consumption_trait[:, None]
        + rng.normal(0, 0.3, (n, T))
    )
    log_spend = 4.0 + 0.8 * (log_size - 6) + 0.006 * (maturity[:, 0] - 50) + rng.normal(0, 0.3, n)

    # Monthly active users: mostly company size, a little maturity.
    active_share = _sigmoid(-0.6 + 0.012 * (maturity - 50) + rng.normal(0, 0.5, (n, T)))
    mau = np.maximum(1, np.round(users[:, None] * active_share)).astype(int)

    # Capabilities: sticky draws, so an account keeps a capability once it has it.
    cap_cols = {}
    for pillar, caps in CAPABILITIES.items():
        for name, difficulty, disc in caps:
            u = rng.random(n)
            p = _sigmoid(disc * (maturity - difficulty) / 10)
            cap_cols[capability_column(name)] = (u[:, None] < p).astype(int)

    # Renewal each cycle.
    shock_by_cycle = np.zeros((n, T))
    shock_by_cycle[:, 0] = s.shock_on_cycle1_renewal * shock
    logit = renewal_logit(
        s, maturity, tenure, log_size[:, None], log_consumption, log_spend[:, None],
        champion[:, None], shock_by_cycle,
    )
    p_renew = _sigmoid(logit)
    renewed = (rng.random((n, T)) < p_renew).astype(int)

    # Counterfactual renewal probability had the year's gain event not happened.
    maturity_no_gain = maturity - gain_amount
    p_renew_no_gain = _sigmoid(renewal_logit(
        s, maturity_no_gain, tenure, log_size[:, None], log_consumption, log_spend[:, None],
        champion[:, None], shock_by_cycle,
    ))
    # Counterfactual had maturity stayed flat since the previous cycle.
    maturity_flat = np.column_stack([maturity[:, 0], maturity[:, :-1]])
    p_renew_flat = _sigmoid(renewal_logit(
        s, maturity_flat, tenure, log_size[:, None], log_consumption, log_spend[:, None],
        champion[:, None], shock_by_cycle,
    ))
    p_renew_plus10 = _sigmoid(renewal_logit(
        s, maturity + 10, tenure, log_size[:, None], log_consumption, log_spend[:, None],
        champion[:, None], shock_by_cycle,
    ))

    # Long-tail event counts: hundreds of features, most of them noise.
    n_tail = 150
    tail_load_size = rng.normal(0.3, 0.2, n_tail)
    tail_load_maturity = rng.normal(0.0, 0.006, n_tail)
    tail_base = rng.normal(1.0, 0.8, n_tail)

    rows = []
    account_id = np.arange(1, n + 1)
    for t in range(T):
        frame = {
            "account_id": account_id,
            "cycle": t + 1,
            "tenure": tenure[:, t],
            "log_size": log_size,
            "users": users,
            "log_spend": log_spend,
            "interactions": np.round(np.exp(log_consumption[:, t])).astype(int),
            "log_interactions": log_consumption[:, t],
            "mau": mau[:, t],
            "maturity_score": score[:, t],
            "renewed": renewed[:, t],
            # Truth columns (never used as features).
            "true_maturity": maturity[:, t],
            "gain_event": gain_event[:, t],
            "p_renew": p_renew[:, t],
            "p_renew_no_gain": p_renew_no_gain[:, t],
            "p_renew_flat": p_renew_flat[:, t],
            "p_renew_plus10": p_renew_plus10[:, t],
        }
        for col, mat in cap_cols.items():
            frame[col] = mat[:, t]
        lam = np.exp(
            tail_base[None, :]
            + tail_load_size[None, :] * (log_size[:, None] - 6)
            + tail_load_maturity[None, :] * (maturity[:, t][:, None] - 50)
            + rng.normal(0, 0.4, (n, n_tail))
        )
        tail = rng.poisson(lam)
        for j in range(n_tail):
            frame[f"evt_{j + 1:03d}"] = tail[:, j]
        rows.append(pd.DataFrame(frame))
    panel = pd.concat(rows, ignore_index=True)

    accounts = pd.DataFrame({
        "account_id": account_id,
        "users": users,
        "log_size": log_size,
        "champion": champion,
        "shock": shock,
    })
    return {"accounts": accounts, "panel": panel, "scenario": s}


def survivors_only(sim: dict, cycle: int = 1) -> dict:
    """Keep only the accounts that renewed in `cycle`, as data with attrition would.

    An account that churns is gone from real data, so every comparison across
    later renewals sees survivors only. The default drops every account that
    missed the first renewal. The truth columns stay, so the planted effect can
    be recomputed for the survivors.
    """
    p = sim["panel"]
    keep = p.loc[(p.cycle == cycle) & (p.renewed == 1), "account_id"]
    accounts = sim["accounts"]
    return {
        **sim,
        "panel": p[p.account_id.isin(keep)].reset_index(drop=True),
        "accounts": accounts[accounts.account_id.isin(keep)].reset_index(drop=True),
    }


def capability_columns() -> list[str]:
    return [capability_column(name) for caps in CAPABILITIES.values() for name, _, _ in caps]


def tail_columns(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c.startswith("evt_")]


def gain_study_frame(sim: dict, threshold: float = 10.0, flat_below: float = 3.0) -> pd.DataFrame:
    """One row per account for the cycle 1 to cycle 2 gain study.

    Treated accounts raised their observed score by at least `threshold` points
    between cycles 1 and 2. Controls stayed flat (a change under `flat_below`
    points in either direction).
    Accounts in between are left out, as in a threshold design.
    """
    p = sim["panel"]
    c1 = p[p.cycle == 1].set_index("account_id")
    c2 = p[p.cycle == 2].set_index("account_id")
    df = pd.DataFrame({
        "tenure": c1.tenure,
        "log_size": c1.log_size,
        "log_spend": c1.log_spend,
        "log_interactions": c1.log_interactions,
        "score_1": c1.maturity_score,
        "score_2": c2.maturity_score,
        "renewed_1": c1.renewed,
        "renewed_2": c2.renewed,
        "p_renew_2": c2.p_renew,
        "p_renew_2_no_gain": c2.p_renew_no_gain,
        "p_renew_2_flat": c2.p_renew_flat,
        "true_maturity_1": c1.true_maturity,
        "true_maturity_2": c2.true_maturity,
        "gain_event": c2.gain_event,
    })
    df["score_change"] = df.score_2 - df.score_1
    df["treated"] = np.where(df.score_change >= threshold, 1, np.where(df.score_change.abs() < flat_below, 0, -1))
    return df[df.treated >= 0].copy()


def true_att(study: pd.DataFrame) -> float:
    """Planted effect on cycle-2 renewal among treated accounts (probability scale).

    The counterfactual is the treated account with its maturity held flat at
    its cycle-1 level, which is what the flat control group stands in for.
    """
    t = study[study.treated == 1]
    return float((t.p_renew_2 - t.p_renew_2_flat).mean())


def true_ame_per_10(sim: dict, cycle: int = 2) -> float:
    """Planted average effect of 10 more points of true maturity on renewal (probability scale)."""
    p = sim["panel"]
    c = p[p.cycle == cycle]
    return float((c.p_renew_plus10 - c.p_renew).mean())
