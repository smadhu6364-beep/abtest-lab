# abtest-lab

This toolkit analyses A/B tests the way growth teams at large consumer apps do: power and MDE, SRM checks, Welch and bootstrap tests, CUPED, the delta method for ratio metrics, Benjamini-Hochberg, sequential testing with mSPRT, and heterogeneous effects with a T-learner uplift model. Every method is checked against 1,000 simulated A/A tests.

**Live page:** https://smadhu6364-beep.github.io/abtest-lab/ (interactive power/MDE calculator and peeking simulator)
**Decision memo:** [reports/READOUT.md](reports/READOUT.md)

> **Synthetic data only.** Users are simulated by `abtest/simulate.py`. No company data is used. Results show how the methods behave. They say nothing about any real product.

## Architecture
```
abtest/
  simulate.py   synthetic app experiment: pre-period history, heavy tails, segment-level
                treatment effects (new/returning, country, device), novelty decay, guardrail
  stats.py      power/MDE/sample size, SRM, Welch, bootstrap, CUPED, delta method (+ naive
                version, kept to show why it is wrong), Benjamini-Hochberg, mSPRT
  uplift.py     segment tables, T-learner (2x GradientBoosting), Qini curve and coefficient
scripts/
  run_analysis.py   full analysis of one fictional launch -> reports/results.json, charts
  aa_validation.py  1,000 A/A tests + peeking study -> reports/aa_results.json, charts
tests/test_stats.py 11 tests (checked against scipy/statsmodels, bootstrap, known values)
docs/               GitHub Pages site (pure HTML + JS, no build step)
```

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install numpy pandas scipy statsmodels scikit-learn matplotlib pytest
python -m pytest -q               # 11 passed
python scripts/run_analysis.py    # about 25 s
python scripts/aa_validation.py   # about 35 s
```

## Results (seed-fixed, from the JSON files)
**One launch (40,000 users, 14 days)**
| | Result |
|---|---|
| SRM | p = 0.65 (clean split) |
| Saves/user, raw Welch | +2.9%, 95% CI -0.6% to +6.5%, p = 0.10 |
| Saves/user, CUPED | +2.5%, 95% CI +0.9% to +4.1%, p = 0.002 |
| CUPED variance reduction | **79.6%** (CI is 45% of the raw width) |
| Saves/session, delta vs naive | p = 0.066 vs p = 0.00005 (naive SE is 2.2x too small) |
| Segments significant (10 tests) | 4 raw, 4 after BH |
| Novelty | lift in saves/session: +4.9% on day 1, about +1.0% over the last 3 days |
| Uplift Qini area | 2,145 in-sample vs 107 held-out (overfitting) |

**1,000 A/A tests (true effect = 0, expected about 5%, 95% band 3.6% to 6.4%)**
| Method | False-positive rate |
|---|---|
| Welch, saves/user | 4.6% |
| CUPED, saves/user | 5.2% |
| Delta method, saves/session | 4.7% |
| Naive per-session ratio test | **20.1%** |
| SRM test (alpha 0.05) | 5.7% |
| Peeking: 20 looks, stop at first p<0.05 | **25.0%** |
| Single look at the end | 4.3% |
| mSPRT, 20 looks (tau = 0.05 sd) | **0.9%** |

The cost of always-valid inference: with a true effect of 0.05 sd and 10,000 users per arm, power is **94.5%** for a single fixed-horizon look and **75.7%** for mSPRT.

## Why mSPRT and not alpha-spending
Alpha-spending (for example O'Brien-Fleming) needs the number and timing of looks fixed in advance. Product teams look at dashboards whenever they like. mSPRT (Johari et al., 2017) gives an always-valid p-value, so you can look at any time, any number of times, and stop when you want. The price is lower power than a single planned look, measured above. The tuning choice is tau, the scale of effects you expect. I set it to the effect size of interest.

## Limits (read before trusting it)
- All data is synthetic. Real data brings bot traffic, logging bugs, interference between users, and carry-over between experiments.
- mSPRT here uses a known or plug-in variance and a normal approximation. Production systems also handle variance estimation and heavy tails inside the sequential test.
- The segment cut did **not** recover the simulated large lift for new users (their CI is wide). France came out significant even though its true effect equals the other countries'. Both are reported, not hidden.
- One launch, one seed. The A/A rates are based on 1,000 runs, so each has about ±1.4 percentage points of Monte Carlo error.
- The T-learner is the simplest uplift learner. X-learners, DR-learners and causal forests are stronger next steps.

See [LEARN.md](LEARN.md) for the concepts in plain English and interview practice.
