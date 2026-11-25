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
3. Model renewal on 173 usage features and read the odds ratios (slide 12).
4. Test whether detailed usage predicts renewal beyond tenure, size, spend, and
   consumption (slide 17).
5. Size a B2B experiment when the brand, not the user, is the unit (slide 23).
6. Estimate whether raising maturity raises renewal with weighting, matching, doubly
   robust estimation, g-computation, and a within-account comparison, then check them
   with a placebo outcome and shuffled labels (slides 18 and 19).
7. Break each method with an unmeasured stable trait, a shock that fades, and a noisy
   score.

## Files

| Path | Contents |
|---|---|
| `notebooks/customer_maturity.py` | Notebook source in jupytext percent format. Edit this file. |
| `notebooks/customer_maturity.ipynb` | The executed notebook, with outputs. |
| `maturity/simulate.py` | The data-generating process and the scenario knobs. |
| `maturity/estimate.py` | The causal estimators, the adjustment ladder, and the checks. |
| `maturity/predict.py` | Odds ratios, AUC comparisons, and the base-rate example. |
| `maturity/power.py` | Power and minimum detectable effect for brand-level tests. |
| `maturity/illustrate.py` | Hand-drawn shapes for slides 21 and 26. |
| `maturity/plots.py` | One chart style for the notebook and the slides: Inter text, UW purple on what to look at, grey for the comparison. Slide charts are drawn at their size on the slide. |
| `fonts/` | Inter, under the SIL Open Font License in `fonts/LICENSE.txt`. Without it, the charts fall back to Helvetica Neue or Arial. |
| `charts/` | Every chart as a PNG. An `sNN_` prefix is the slide number; `nb_` charts appear only in the notebook. `nb_mild_trait_estimates` is the backup for questions about a missed confounder. |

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

## What the simulation leaves out

- Accounts never leave the panel. Real data has attrition, and conditioning on survival
  adds its own bias.
- The planted effect is the same for every account. Real effects vary, and estimators
  weight accounts differently when they do.
- An experiment's nudged gain is assumed to be worth what an organic gain is. That
  surrogate assumption needs its own test, such as a long-run holdout.
