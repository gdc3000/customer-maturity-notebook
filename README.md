# Customer maturity notebook

This repository rebuilds every chart in the UW MSDS Industry Speaker Series talk
"Customer maturity: our journey to measure usage and tie it to customer outcomes"
(December 4, 2026) from simulated data.

Nothing here is real company data. The simulation plants a known causal effect of
maturity on renewal, so you can check each method against the truth and then break it
on purpose. The charts show how the methods behave, not what any team found.

## What the notebook covers

1. Simulate ~5,000 B2B accounts over three annual renewals.
2. Breadth (the maturity score) against consumption (slide 4).
3. Model renewal on 173 usage features and read the odds ratios (slide 16).
4. Test whether detailed usage predicts renewal beyond tenure, size, spend, and
   consumption (slide 21).
5. Size a B2B experiment when the brand, not the user, is the unit (slide 28).
6. Estimate whether raising maturity raises renewal with weighting, matching, doubly
   robust estimation, g-computation, and a within-account comparison, then check them
   with a placebo outcome and shuffled labels (slides 22 and 23).
7. Break each method with an unmeasured stable trait, a shock that fades, and a noisy
   score.
8. Drop the accounts that churned at the first renewal and see which methods hold up.

## Files

| Path | Contents |
|---|---|
| `notebooks/customer_maturity.py` | Notebook source in jupytext percent format. Edit this file. |
| `notebooks/customer_maturity.ipynb` | The executed notebook, with outputs. |
| `maturity/simulate.py` | The data-generating process and the scenario knobs. |
| `maturity/estimate.py` | The causal estimators, the adjustment ladder, and the checks. |
| `maturity/predict.py` | Odds ratios, AUC comparisons, and the base-rate example. |
| `maturity/power.py` | Power and minimum detectable effect for brand-level tests. |
| `maturity/illustrate.py` | Hand-drawn shapes for slides 27 and 31. |
| `maturity/plots.py` | One chart style for the notebook and the slides: Inter text, UW purple on what to look at, grey for the comparison. Slide charts are drawn at their size on the slide. |
| `fonts/` | Inter, under the SIL Open Font License in `fonts/LICENSE.txt`. Without it, the charts fall back to Helvetica Neue or Arial. |
| `charts/` | Every chart as a PNG. An `sNN_` prefix is the chart's slide number in the deck; `nb_` charts appear only in the notebook. `nb_mild_trait_estimates` is the backup for questions about a missed confounder. |

## Run it

You need [uv](https://docs.astral.sh/uv/).

1. Install the dependencies:

   ```sh
   uv sync
   ```

2. Execute the notebook and regenerate the charts (~1 minute):

   ```sh
   uv run python build.py
   ```

To explore interactively, open `notebooks/customer_maturity.py` in Jupyter with the
jupytext extension, or open the `.ipynb` file.

## Break the methods yourself

Each scenario in `maturity/simulate.py` changes one assumption. Start from `BASE` and
change one knob at a time.

| Scenario | What changes | What it fools |
|---|---|---|
| `BASE` | Nothing. Every confounder is measured. | Nothing. Every adjusted method lands near the planted effect. |
| `STABLE_CONFOUNDER` | An unmeasured trait raises both gains and renewal. | The four adjusted estimators, which agree with each other and miss together. |
| `MILD_TRAIT` | A smaller version of the same trait. | The adjusted estimators, by less than the placebo check can reliably detect. |
| `BOUNCE_BACK` | A rough year lowers renewal and triggers a push that raises maturity. | The within-account comparison, which mistakes the bounce for an effect. |
| `NOISY_SCORE` | More yearly noise in the observed score. | The adjusted estimators, through regression to the mean. |
| `RENEWAL_TRAIT` | An unmeasured trait raises renewal and nothing else. | Nothing on the full panel. Pair it with `survivors_only()` to test whether attrition selects on the trait. |

## Attrition

The simulated panel keeps an account after it misses a renewal. Real data often loses
an account when it churns, so every comparison across renewals sees survivors only.
`survivors_only()` in `maturity/simulate.py` drops the accounts that churned at the
first renewal (~23%), and the end of section 6 in the notebook reruns the gain study on
the survivors. Averaged over 20 datasets of 20,000 accounts, in points of renewal:

| Scenario | Planted effect, survivors | Four adjusted estimators | Within-account | No adjustment |
|---|---|---|---|---|
| `BASE` | +5.9 | +5.9 to +6.2 | +1.0 | +0.7 |
| `RENEWAL_TRAIT` | +5.7 | +5.7 to +5.9 | +1.0 | +0.7 |
| `STABLE_CONFOUNDER` | +4.9 | +10.4 to +10.7 | +4.6 | +4.7 |

- The planted effect shrinks from +6.7 on the full panel to +5.9, because survivors
  sit closer to 100% renewal and a gain buys them fewer points. Attrition changes who
  the answer describes.
- The four adjusted estimators stay within ~0.3 points of the survivors' planted
  effect, including when a hidden trait drives renewal and therefore survival. They
  control the starting score and the baseline covariates, which carry most of what
  decided survival.
- The within-account comparison collapses to the unadjusted gap, +1.0 against +5.9.
  Every survivor renewed the first time, so it compares second renewals across accounts
  with no adjustment.
- The cycle-1 placebo has nothing to explain, since every survivor renewed at cycle 1.
  It works on the full panel only because churned accounts stay. With real data, use a
  placebo outcome from before the gain window, such as platform usage, and hold it out
  of the covariates, since adjusting for it would balance it by construction.

Accounts that hold several contracts on different renewal dates escape the
within-account problem: they can lose one contract and stay in the data with a real
"no." Shared fate cuts the other way, since one champion leaving can sink several
renewals at once. The simulation doesn't model contracts within accounts.

## What the simulation leaves out

- Contracts within accounts. The panel keeps every account after a missed renewal,
  and `survivors_only()` drops whole accounts, but nothing models an account that loses
  one contract and keeps the rest.
- The planted effect is the same for every account. Real effects vary, and estimators
  weight accounts differently when they do.
- An experiment's nudged gain is assumed to be worth what an organic gain is. That
  surrogate assumption needs its own test, such as a long-run holdout.
