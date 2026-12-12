# Experiment readout: "Related Pins carousel" on the home feed

> **Synthetic data.** This is a fictional launch built on simulated users (`abtest/simulate.py`) to show how a growth-team decision memo is written. It is not Pinterest data, and no real product is described.
> Reproduce it with `python scripts/run_analysis.py` (seed 42). Every number below comes from `reports/results.json`.

| | |
|---|---|
| **Decision** | **Ship on iOS and Android behind a 5% long-term holdout. Do not ship on web.** |
| Primary metric | Saves per user over 14 days (CUPED-adjusted) |
| Result | **+2.5% (95% CI +0.9% to +4.1%), p = 0.002** |
| Sample | 40,000 users, 50/50 split (19,954 control / 20,046 treatment) |
| Health check | SRM chi-square p = 0.65, so the split looks clean |

## 1. What we tested
Treatment users saw a carousel of related Pins under each Pin they saved. Hypothesis: it raises saves (our engagement proxy) without hurting session volume or raising negative feedback.

## 2. Primary result
| Method | Lift | 95% CI | p |
|---|---|---|---|
| Welch t-test, raw | +2.9% | -0.6% to +6.5% | 0.10 |
| Bootstrap (2,000 resamples), raw | same point | -0.6% to +6.6% | n/a |
| **CUPED (pre-period saves)** | **+2.5%** | **+0.9% to +4.1%** | **0.002** |

CUPED removed **79.6% of the variance** in saves, so the CI is **45% of the raw width**. The raw test was underpowered: before launch, the minimum detectable effect at 20,000 users per arm was about 5.6% of the pre-period mean (80% power, alpha 0.05). Without CUPED we would have been at the edge of "inconclusive". The two point estimates differ (2.9% vs 2.5%) because CUPED strips noise out of the estimate. It does not change what is being estimated.

## 3. Secondary metric: saves per session (ratio)
- Delta method (user as the unit): **+2.1%, p = 0.066.** Not significant on its own.
- The naive per-session test gives p = 0.00005 on the same data. Its standard error is 2.2x too small because it treats sessions from the same user as independent. In 1,000 A/A tests it flagged **20.1%** of null experiments as significant, against 4.7% for the delta method. We report the delta method.

## 4. Guardrails (no harm detected)
| Guardrail | Change | 95% CI | p |
|---|---|---|---|
| Hides per session (negative feedback) | +0.4% | about -4% to +5% | 0.85 |
| Sessions per user (CUPED) | -0.5% | -1.4% to +0.4% | 0.24 |

"Not significant" does not mean "proven safe". The hides CI still allows a rise of about 5%. The simulator includes a true +2% rise in hides, and this test cannot see it. That is one reason for the holdout.

## 5. Who it works for (10 segments, Benjamini-Hochberg at 5% FDR)
- Significant after correction: returning users (+3.5%), Android (+4.0%), iOS (+3.4%), France (+6.7%).
- **Web: -2.2% (CI crosses zero).** There is no evidence it helps on web, which fits the feature not being built for web.
- New users: +1.1%, not significant. Their pre-period history is thin, so CUPED helps them least and their CI stays wide. **Caveat:** the simulator gives new users the *largest* true lift, so the segment cut has missed a real effect here. Absence of evidence is not evidence of absence.
- France stands out, but the simulated truth for France equals other countries. It is most likely noise that survived correction. Do not build a France strategy on it without a replication.

## 6. Risks
1. **Novelty.** Daily lift in saves/session fell from about +4.9% on day 1 to about +1.0% averaged over the last 3 days. The 14-day average therefore overstates the long-run effect. The **5% holdout for 8 weeks** measures the effect once it settles.
2. **Hides guardrail is underpowered** (see section 4). Watch it in the holdout.
3. **Uplift model is weak.** A T-learner scored a Qini area of 2,145 in-sample but only 107 on held-out users. Do not use it for targeting yet.

## 7. Recommendation
Ship to app users (iOS + Android) with a 5% long-term holdout. Revisit at 8 weeks with: (a) long-run lift, (b) hides per session, and (c) a dedicated new-user test sized for that segment. Leave web on control.
