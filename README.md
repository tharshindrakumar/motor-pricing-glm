# Motor insurance pricing: Poisson–Gamma GLMs vs gradient boosting

> **Question:** How should a motor insurer price third-party liability cover, and how much does a machine-learning model add over a traditional GLM?
> **Answer:** A Poisson frequency GLM ranks claim risk well (Gini 0.279 on held-out data); a gradient-boosting model with Poisson loss ranks better (Gini 0.334) and the double-lift chart confirms its extra signal is real, but it gives up the readable relativity table that pricing teams use.

Using 678,000 French motor policies, I built the standard frequency–severity pricing model: a Poisson GLM for how often policyholders claim and a Gamma GLM for how much each claim costs, multiplied to give a pure premium. I then benchmarked the frequency model against a gradient-boosting model on a 20% test set. Bonus-malus history, vehicle age and population density are the strongest drivers of claim frequency. The boosted model separates low and high risks noticeably better, which suggests the GLM is missing non-linear effects or interactions that could be added to it.

## Data

- **Source:** freMTPL2freq and freMTPL2sev from the R package [CASdatasets](https://github.com/dutangc/CASdatasets), via OpenML ([41214](https://www.openml.org/d/41214), [41215](https://www.openml.org/d/41215)); CC0 on OpenML.
- **Size:** 678,013 policies × 12 columns (358,360 policy-years of exposure, 36,056 claims) and 26,639 claim amounts.
- **Preparation:** capped claim counts at 4 and exposure at 1 year; capped individual claims at the 99.5th percentile (€34,387), which removes about 25% of total claim cost and would be covered by a large-loss loading in practice; joined claim amounts to policies (9,116 policies with claims have no amount recorded, a known gap in this data).

Raw data isn't committed. See [`data/README.md`](data/README.md) for how to download it.

## Method

1. **Exploratory analysis** ([`01_explore`](notebooks/01_explore.ipynb)): exposure-weighted claim frequency by driver age, vehicle age, bonus-malus, area, vehicle power, density and region.
2. **Models** ([`02_model`](notebooks/02_model.ipynb)):
   - Poisson frequency GLM with a `log(Exposure)` offset (statsmodels), with banded driver and vehicle age, categorical vehicle power, brand, fuel and region, and continuous bonus-malus and log density.
   - Gamma severity GLM (log link) on average claim size, weighted by claim count.
   - Pure premium = frequency × severity.
   - Benchmark: scikit-learn `HistGradientBoostingRegressor` with Poisson loss and exposure weights, early stopping on a validation slice.
3. **Validation:** 80/20 train–test split with a fixed seed; Poisson deviance, Gini (Lorenz curve), lift and double-lift charts on the test set.

## Results

Test set (135,603 policies, 7,343 claims):

| Model | Poisson deviance | Gini | Notes |
| --- | --- | --- | --- |
| Null (average frequency) | 0.630 | 0 | Same frequency for everyone |
| Poisson GLM | 0.599 | 0.279 | Interpretable relativities; predicted/actual claims 0.98 |
| GBM (Poisson loss) | 0.578 | 0.334 | 240 trees; predicted/actual claims 0.99 |

The pure-premium GLM (frequency × severity) has a Gini of 0.264 on capped claim cost.

![Double-lift chart](reports/figures/02_double_lift.png)

Sorted by how much the GBM disagrees with the GLM, actual claim frequency follows the GBM, not the GLM: the GBM's extra signal is real.

## Limitations and next steps

- Severity has a weak signal and a heavy tail; large claims are capped rather than modelled.
- One train–test split; cross-validation would show how stable the Gini gap is.
- Next: add GBM-suggested interactions to the GLM, try a Tweedie GLM on pure premium, add a large-loss loading, and build a small quote app on top of the GLM.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data
```

Then run the notebooks in `notebooks/` in order. Every random step uses the seed in `src/config.py`, so results reproduce exactly.

## Repository layout

```
data/raw/          downloaded data (git-ignored)
data/processed/    cleaned data (git-ignored)
notebooks/         01_explore.ipynb, 02_model.ipynb
src/               config (seed, paths) and the download script
reports/           results.json and figures
```
