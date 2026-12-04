# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # From usage events to causal evidence: a synthetic walk-through
#
# This notebook accompanies the UW MSDS Industry Speaker Series talk on
# December 4, 2026, "Customer maturity: our journey to measure usage and tie it
# to customer outcomes." It rebuilds every chart in the talk from simulated data.
#
# **Nothing here is real company data.** The accounts, features, and effects
# are invented. The simulation plants a known causal effect of maturity on
# renewal, so you can see which methods recover it and which ones a plausible
# mistake fools. The charts show how the methods behave, not what any team
# found.
#
# The notebook follows the talk:
#
# 1. Simulate ~5,000 accounts over three annual renewals.
# 2. Breadth against consumption (slide 4).
# 3. Model renewal on hundreds of usage features (slide 16).
# 4. Ask whether detailed usage predicts renewal beyond tenure, size, spend,
#    and consumption (slide 21).
# 5. Size a B2B experiment (slide 28).
# 6. Ask whether raising maturity raises renewal (slides 22 and 23), break
#    the methods on purpose, and drop the accounts that churned.
# 7. Two illustrative shapes (slides 27 and 31) and one reporting trap.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from IPython.display import Image, display

from maturity import estimate, illustrate, plots, power, predict
from maturity.simulate import (
    BASE, BOUNCE_BACK, MILD_TRAIT, NOISY_SCORE, RENEWAL_TRAIT, STABLE_CONFOUNDER, gain_study_frame, simulate,
    survivors_only, true_ame_per_10, true_att,
)

pd.set_option("display.precision", 3)
CHARTS = ROOT / "charts"


def show(fig, name):
    path = plots.save(fig, name, CHARTS)
    plots.plt.close(fig)
    display(Image(filename=str(path), width=900))


# %% [markdown]
# ## 1. Simulate the accounts
#
# Each account has a tenure, a company size, a consumption level (interactions
# run per year), and a true maturity between 0 and 100. Three things make the
# problem realistic:
#
# - **Tenure and size drive both usage and renewal.** Older, larger accounts
#   are further along and renew more, so a raw comparison flatters maturity.
# - **Accounts that gain maturity start from a lower base.** Newer accounts
#   with room to grow get onboarding pushes, so gainers look worse before they
#   gain.
# - **The score is measured with error.** The observed score is true maturity
#   plus a stable error (a wrong license mapping) and a small yearly error
#   (events missed that year).
#
# Renewal depends on tenure, size, consumption, and true maturity. The planted
# effect is 0.30 on the log-odds scale per 10 points of maturity.
#
# Each account also gets 18 capability flags in three pillars (Listen,
# Understand, Act), monthly active users, and 150 long-tail event counts that
# are mostly noise. An account adopts a capability once its maturity passes the
# capability's difficulty and keeps it after that.

# %%
sim = simulate(BASE)
panel = sim["panel"]
panel.groupby("cycle")[["renewed", "maturity_score", "true_maturity", "interactions", "mau"]].mean()

# %%
print(f"{panel.account_id.nunique():,} accounts, {panel.cycle.nunique()} renewal cycles, "
      f"{panel.shape[1]} columns")
print(f"Correlation of the observed score with true maturity: "
      f"{np.corrcoef(panel.maturity_score, panel.true_maturity)[0, 1]:.2f}")

# %% [markdown]
# ## 2. Breadth and consumption are different axes (slide 4)
#
# Consumption is how much a customer runs. Maturity is how broadly they use
# the platform. They're correlated through size and tenure, but far from the
# same thing, and each one carries its own renewal risk. Non-renewals (purple)
# thin out to the right and toward the top.

# %%
show(plots.breadth_vs_consumption(panel), "s04_breadth_vs_consumption")
c1 = panel[panel.cycle == 1]
print(f"Correlation of score and log interactions: {np.corrcoef(c1.maturity_score, c1.log_interactions)[0, 1]:.2f}")
quadrant = pd.DataFrame({
    "broad": c1.maturity_score >= c1.maturity_score.median(),
    "heavy": c1.log_interactions >= c1.log_interactions.median(),
    "renewed": c1.renewed,
})
quadrant.groupby(["broad", "heavy"]).renewed.mean().unstack()

# %% [markdown]
# ## 3. Model renewal on hundreds of usage features (slide 16)
#
# The first question was predictive: which usage goes with renewal? A random
# forest on every feature predicts about as well as a logistic model on the
# capabilities, and the logistic model gives odds ratios a product team can
# act on.
#
# Training uses renewal cycles 1 and 2; testing uses cycle 3. A time-based
# holdout keeps a later year out of training, which is how the model gets used.

# %%
fl = predict.forest_vs_logistic(panel)
print(f"Random forest on {fl['n_features_rf']} features: test AUC {fl['auc_rf']:.3f}")
print(f"Logistic model on capabilities and controls: test AUC {fl['auc_logistic']:.3f}")

# %% [markdown]
# Each odds ratio compares accounts that use a capability with accounts that
# don't, holding tenure, size, and consumption fixed. "2× the odds" isn't
# "twice as likely": with renewal around 80%, doubling the odds moves the
# probability by roughly 10 percentage points. These are associations, and the
# rest of the notebook is about when an association becomes an effect.

# %%
ors = predict.capability_odds_ratios(panel)
show(plots.odds_ratio_forest(ors, top=10), "s16_odds_ratios")
show(plots.odds_ratio_forest(ors), "nb_odds_ratios_all")
ors

# %% [markdown]
# ### The base-rate problem
#
# Most accounts renew, so a model with a 0.5 cutoff predicts that almost
# everyone renews. It looks accurate and misses most of the accounts you'd
# want to save. Judge a churn model on precision and recall for non-renewal
# and on calibration, and pick the cutoff from the cost of a missed
# non-renewal against a wasted save call.

# %%
cm = fl["confusion"]
caught = cm.loc["Didn't renew", "Predicted: didn't renew"] / cm.loc["Didn't renew"].sum()
accuracy = np.trace(cm.to_numpy()) / cm.to_numpy().sum()
print(f"Renewal rate in the test year: {fl['base_rate_renew']:.0%}")
print(f"Accuracy at a 0.5 cutoff: {accuracy:.0%}, share of non-renewals caught: {caught:.0%}")
cm

# %% [markdown]
# ## 4. Does detailed usage add anything beyond the obvious? (slide 21)
#
# The skeptic's question: maturity might mark big, old accounts that would
# renew anyway. If so, it adds nothing once you know tenure, size, spend, and
# consumption. Compare four models on the held-out year.

# %%
aucs = predict.auc_comparison(panel)
show(plots.auc_dots(aucs), "nb_auc_absolute")
aucs

# %% [markdown]
# The question is what each feature set adds, so this chart shows the
# difference from the controls-only model. Every model is scored on the same
# bootstrap draws of the test year, which makes the interval about the
# difference rather than two overlapping intervals.

# %%
lift = predict.auc_lift(panel)
show(plots.auc_lift(lift), "nb_auc_lift")
lift

# %% [markdown]
# Monthly active users add almost nothing beyond the controls, because MAU
# mostly measures company size. The maturity score and the detailed
# capabilities both add lift. That's the 2x2 from slide 4 holding up in a
# model.

# %% [markdown]
# The skeptic's question has a sharper form: high-spend accounts renew more
# *and* use more, so does maturity say anything once you look within a spend
# level? Split accounts into spend thirds and fit renewal on maturity inside
# each one. The planted effect is the same on the log-odds scale in every
# segment, so the odds ratios match. On the renewal-rate scale the gain is
# smallest for high spenders, because they sit near the ceiling.

# %%
seg = predict.spend_segments(panel)
show(plots.spend_segments(seg), "s21_spend_segments")
seg["summary"]

# %% [markdown]
# Maturity still predicts renewal inside every third, and each estimated gain
# lands close to the planted one. Separate models per segment are one way to
# see this. A single model with a maturity-by-segment interaction, or a
# multilevel model that lets the slope vary by segment and pools the small
# ones toward the average, answers the same question with fewer parameters.

# %% [markdown]
# ## 5. Why B2B experiments run out of units (slide 28)
#
# When the admin configures a feature for the whole brand, the brand is the
# unit you randomize. Users in the same brand behave alike, so a brand of 400
# users carries much less information than 400 independent users. Then the
# eligible brands shrink with every business rule.

# %%
accounts = sim["accounts"]
funnel = power.exclusion_funnel(accounts.users.to_numpy(), accounts.log_size.to_numpy())
funnel

# %%
# Power curves for the brands left at the end of the funnel, randomized two ways.
final = funnel.attrs["final_users"]
curves = power.power_curves(final, lifts=np.linspace(0, 0.4, 81))
show(plots.power_curves(curves, n_brands=len(final), n_users=int(final.sum())), "s28_power_curves")
show(plots.mde_funnel(funnel), "nb_mde_funnel")

# %% [markdown]
# ## 6. Does raising maturity raise renewal? (slides 22 and 23)
#
# Prediction says mature accounts renew. Paying Customer Success on maturity
# assumes something stronger: if a rep raises an account's maturity, renewal
# follows. That's a causal question.
#
# The study compares accounts whose observed score rose by 10 or more points
# between cycles 1 and 2 (treated) with accounts whose score stayed within 3
# points (flat controls), on cycle-2 renewal. The planted effect is known, so
# every estimate can be checked against it.

# %%
study = gain_study_frame(sim)
truth = true_att(study)
print(f"{int(study.treated.sum()):,} treated, {int((study.treated == 0).sum()):,} flat controls")
print(f"Planted effect among treated accounts: {100 * truth:+.1f} percentage points")
study.groupby("treated")[["tenure", "score_1", "log_size", "renewed_1", "renewed_2"]].mean()

# %% [markdown]
# Treated accounts start about 10 points lower and a year newer. That's the
# trap: a raw comparison of cycle-2 renewal nets the gain's benefit against a
# weaker starting position.
#
# ### The adjustment ladder (slide 22)
#
# Two comparisons answer different versions of the question:
#
# - **Levels:** do accounts with a higher score renew more? Adjusting for
#   tenure and size *shrinks* this estimate, because those confounders inflate
#   the raw gap.
# - **Changes:** do accounts that gained renew more than flat accounts?
#   Adjusting *grows* this estimate, because gainers start lower.
#
# Each estimate is shown as a share of its own planted effect and averaged
# over 50 simulated datasets, so the chart shows the methods and not one
# draw's noise.

# %%
ladders = []
for seed in range(50):
    s = simulate(BASE.with_(seed=seed))
    st = gain_study_frame(s)
    lad = estimate.adjustment_ladder(s, st, true_ame_per_10(s), true_att(st))
    ladders.append(lad.assign(seed=seed))
ladders = pd.concat(ladders)
ladder = (ladders.groupby(["comparison", "step"], sort=False)[["estimate", "share_of_truth"]]
          .mean().reset_index())
order = [s for s, _ in estimate.LADDER_STEPS]
ladder["step"] = pd.Categorical(ladder.step, order, ordered=True)
ladder = ladder.sort_values(["comparison", "step"]).reset_index(drop=True)
ladder["step"] = ladder.step.astype(str)
show(plots.adjustment_ladder(ladder), "s22_adjustment_ladder")
ladder.pivot(index="step", columns="comparison", values="share_of_truth").loc[order]

# %% [markdown]
# ### Methods with different assumptions (slide 23)
#
# Four estimators assume you measured every confounder:
#
# - **Weighting** reweights flat accounts to look like the treated ones.
# - **Matching** pairs each treated account with the most similar flat one.
# - **G-computation** models renewal for flat accounts and predicts what the
#   treated accounts would have done without the gain.
# - **Doubly robust** combines the two and is right if either model is right.
#
# A fifth, **within-account**, compares each account with itself across two
# renewals. It needs no list of confounders, as long as they don't change over
# time. Two checks should return zero: a **placebo outcome** (cycle-1 renewal,
# which a later gain can't cause) and **shuffled labels**.
#
# The cycle-1 placebo works here only because the simulated panel keeps the
# accounts that missed the first renewal. In real data, every account still
# present at the second renewal passed the first, so cycle-1 renewal has
# nothing left to explain. A real study needs a placebo outcome from before the
# gain window, such as platform usage, held out of the covariates, since
# adjusting for it would balance it by construction. The two placebos catch
# different things. A prior renewal moves with any hidden trait that drives
# renewal, so it flags the champion below. Usage before the window is mostly
# explained by the measured covariates, so it checks that the adjustment
# balanced what was measured.

# %%
est = estimate.all_estimates(sim, study, n_boot=200)
show(plots.estimates_by_assumption(est, truth), "s23_estimates")
est.assign(truth=truth)[["group", "method", "estimate", "low", "high", "truth"]]

# %%
shuffled = estimate.shuffled_labels(study, n_perm=200)
show(plots.shuffled_histogram(shuffled["draws"], estimate.att_aipw(study)), "nb_shuffled_labels")

# %% [markdown]
# One dataset can land high or low by chance. Across 30 simulated datasets,
# the four adjusted estimators center on the planted effect, the raw
# comparison misses badly, and the within-account estimate is unbiased but
# noisier, because it uses only the change within each account.

# %%
mc = []
for seed in range(100, 130):
    s = simulate(BASE.with_(seed=seed))
    st = gain_study_frame(s)
    t = true_att(st)
    mc.append({"method": "No adjustment", "error": estimate.difference_in_means(st) - t})
    for name, fn in estimate.ESTIMATORS.items():
        mc.append({"method": name, "error": fn(st) - t})
    mc.append({"method": "Within-account", "error": estimate.within_account(s, st)["estimate"] - t})
mc = pd.DataFrame(mc)
show(plots.monte_carlo(mc), "nb_monte_carlo")
mc.groupby("method", sort=False).error.agg(["mean", "std"]).mul(100).round(2)

# %% [markdown]
# ### Break it on purpose
#
# Every method rests on an assumption. Each scenario below breaks one.
#
# - **A stable trait you didn't measure.** An executive champion makes an
#   account likelier to gain maturity and likelier to renew, every year. The
#   four adjusted estimators agree with each other and miss together. The
#   within-account estimate differences the champion out.
# - **A shock that fades.** A rough year lowers cycle-1 renewal and triggers a
#   Customer Success push that raises maturity. Renewal bounces back on its
#   own. The within-account estimate mistakes the bounce for an effect; the
#   adjusted estimators compare cycle-2 renewal only and aren't fooled.
# - **A noisy score.** With more yearly noise, accounts whose cycle-1 score was
#   low by chance look like gainers, and their true starting point is higher
#   than the adjustment assumes. The adjusted estimators overshoot, a form of
#   regression to the mean.

# %%
scenarios = {"base": BASE, "stable": STABLE_CONFOUNDER, "bounce_back": BOUNCE_BACK, "noisy_score": NOISY_SCORE}
titles = {
    "base": "Every confounder measured",
    "stable": "A stable trait unmeasured",
    "bounce_back": "A shock that fades",
    "noisy_score": "A noisy score",
}
results, checks = {}, []
for key, sc in scenarios.items():
    s = simulate(sc)
    st = gain_study_frame(s)
    t = true_att(st)
    e = estimate.all_estimates(s, st, n_boot=100)
    results[key] = (e, t)
    checks.append({"scenario": titles[key], "planted": t,
                   **{m: v for m, v in zip(e.method, e.estimate)}})
show(plots.failure_cases(results, titles), "nb_failure_cases")
pd.DataFrame(checks).set_index("scenario").mul(100).round(1)

# %% [markdown]
# Two lessons from the table:
#
# - Agreement among methods that share an assumption isn't evidence for that
#   assumption. In the stable-trait case the four adjusted estimators agree
#   closely and are all wrong.
# - The placebo outcome flags both unmeasured-confounder cases: it comes back
#   well away from zero. A placebo near zero is evidence, not proof.
#
# When the four adjusted estimators agree and the within-account estimate
# comes in lower but positive, a stable trait you didn't measure is one
# explanation, and the within-account number is the floor.
#
# A milder trait makes the point sharper. It pushes the four adjusted
# estimators up together and leaves the within-account estimate on the planted
# effect. It moves the placebo by an amount close to the placebo's own noise,
# so one dataset may flag it and the next may not. A placebo near zero rules
# out big confounders, not small ones.

# %%
s_mild = simulate(MILD_TRAIT)
st_mild = gain_study_frame(s_mild)
t_mild = true_att(st_mild)
e_mild = estimate.all_estimates(s_mild, st_mild, n_boot=200)
show(plots.estimates_by_assumption(e_mild, t_mild), "nb_mild_trait_estimates")
e_mild.assign(truth=t_mild)[["group", "method", "estimate", "low", "high", "truth"]]

# %% [markdown]
# ### When churned accounts drop out
#
# The simulated panel keeps every account through all three renewals. Real
# data often loses an account the moment it churns, so any comparison across
# renewals sees survivors only. `survivors_only()` drops every account that
# missed the first renewal, and the cell below reruns the gain study on the
# survivors in three scenarios: every confounder measured, a hidden trait that
# raises renewal and nothing else, and the champion from the stable-trait case.
# Each row averages 20 datasets of 20,000 accounts, in points of renewal.

# %%
attrition_scenarios = {
    "Every confounder measured": BASE,
    "A hidden trait raises renewal only": RENEWAL_TRAIT,
    "A stable trait unmeasured": STABLE_CONFOUNDER,
}
rows = []
for label, sc in attrition_scenarios.items():
    for seed in range(20):
        s = simulate(sc.with_(seed=seed, n_accounts=20_000))
        sv = survivors_only(s)
        st = gain_study_frame(sv)
        row = {
            "scenario": label,
            "churned at renewal 1": 1 - len(sv["accounts"]) / len(s["accounts"]),
            "planted, full panel": true_att(gain_study_frame(s)),
            "planted, survivors": true_att(st),
        }
        for name, fn in estimate.ESTIMATORS.items():
            row[name] = fn(st)
        row["Within-account"] = estimate.within_account(sv, st)["estimate"]
        row["No adjustment"] = estimate.difference_in_means(st)
        rows.append(row)
attrition = pd.DataFrame(rows).groupby("scenario", sort=False).mean().mul(100).round(1)
attrition

# %% [markdown]
# The planted effect shrinks, from about 6.7 points on the full panel to 5.9
# among survivors. Survivors sit closer to 100% renewal, so a gain buys them
# fewer points. Attrition changes who the answer describes.
#
# The four adjusted estimators hold, even with a hidden trait that drives
# renewal and therefore survival. They control the starting score and the
# baseline covariates, which carry most of what decided who survived, and
# gainers and flat accounts share the fact of having survived. Each account
# still contributes a cycle-2 renewal that can go either way. The champion
# fools them as it did on the full panel.
#
# The within-account comparison collapses to the unadjusted gap. Every
# survivor renewed at cycle 1, so the change in renewal is the cycle-2 renewal
# minus one, and the regression compares cycle-2 renewal across accounts with
# no adjustment at all. The gainers' weaker start cancels most of the gain, as
# it did in the raw comparison. The cycle-1 placebo fails for the same reason:
# every survivor renewed at cycle 1, so there's nothing for it to explain.
#
# A real study can escape this through accounts that hold several contracts
# on different renewal dates. Such an account can lose one contract and stay
# in the data with a real "no," which is what this panel assumes for every
# account. Shared fate cuts the other way, since one champion leaving can sink
# several of an account's renewals at once. The simulation doesn't model
# contracts within accounts.

# %% [markdown]
# ## 7. Illustrative shapes (slides 27 and 31)
#
# These two charts show a shape, not an estimate, so they hide their axis
# values. Slide 27 is an experiment where the new design cut use and the team
# reverted it. Slide 31 is maturity turning a few quarters before renewal does.

# %%
show(plots.failed_launch(illustrate.failed_launch()), "s27_failed_launch")
show(plots.leading_indicator(illustrate.leading_indicator()), "s31_leading_indicator")

# %% [markdown]
# ## 8. The median-of-aggregates trap
#
# A dashboard reports the median score in each pillar, and someone adds the
# medians to describe the typical account. No account looks like that. Medians
# don't add: the median of a sum isn't the sum of the medians, and the median
# account in one pillar isn't the median account in another.

# %%
from maturity.simulate import CAPABILITIES, capability_column  # noqa: E402

c1 = panel[panel.cycle == 1].copy()
for pillar, caps in CAPABILITIES.items():
    cols = [capability_column(n) for n, _, _ in caps]
    c1[pillar] = c1[cols].sum(axis=1)
c1["total"] = c1[list(CAPABILITIES)].sum(axis=1)
medians = c1[list(CAPABILITIES)].median()
print("Median capabilities per pillar:", medians.to_dict())
print(f"Sum of the pillar medians: {medians.sum():.0f} of 18")
print(f"Median of the totals:      {c1.total.median():.0f} of 18")
at_all_medians = (c1[list(CAPABILITIES)] == medians).all(axis=1).mean()
print(f"Share of accounts at the median in all three pillars: {at_all_medians:.0%}")

# %% [markdown]
# ## What this notebook leaves out
#
# - Contracts within accounts. The panel keeps an account after it misses a
#   renewal, as an account with several contracts would. Section 6 drops the
#   accounts that churned to show what attrition does, but nothing here models
#   an account that loses one contract and keeps the rest.
# - The planted effect is the same for every account. Real effects vary, and
#   different estimators weight accounts differently when they do.
# - A nudged gain from an experiment is assumed to be worth what an organic
#   gain is. That surrogate assumption is the one slide 25 leans on, and it
#   needs its own test, such as a long-run holdout.
#
# Change the scenario knobs in `maturity/simulate.py` and rerun to see how far
# each method bends before it breaks.
