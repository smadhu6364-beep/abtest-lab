# LEARN.md: the ideas behind abtest-lab, in plain English

Read this alongside the code. Each section names the function that does the work.

## 1. Power, MDE and sample size (`stats.sample_size_per_arm`, `mde`, `power_at`)
- **Power** is the chance your test detects an effect that is really there. The usual target is 80%.
- **MDE (minimum detectable effect)** is the smallest effect you can reliably detect with the users you have.
- The formula is n per arm = 2 (z_alpha/2 + z_power)^2 sd^2 / MDE^2. Halving the MDE needs **4x the users**.
- In this project the MDE was about 5.6% of the mean before CUPED. A 2.5% true lift would usually have been missed, which is why variance reduction matters.

## 2. SRM: sample ratio mismatch (`stats.srm_check`)
You planned a 50/50 split and got 50,000 vs 51,000 users. A chi-square test asks whether a gap that size could be chance. If p < 0.001, something is broken (assignment, logging, bots, a redirect that drops users), and **no metric result can be trusted**. Always check SRM first.

## 3. Welch t-test and bootstrap (`stats.welch`, `bootstrap_ci`)
- Welch compares two means without assuming equal variances. Saves per user are heavy-tailed, but with thousands of users the average is still close to normal (the central limit theorem). The A/A study confirms it: 4.6% false positives.
- The bootstrap resamples users with replacement and reads the CI from the spread of the resampled differences. It needs no formula, and the test file checks it lands near Welch.

## 4. CUPED (`stats.cuped_adjust`, `cuped_test`)
- Much of the variation in saves comes from people who were always heavy savers, not from the treatment. CUPED subtracts the part of each user's outcome you could predict from their **pre-experiment** behaviour: Y_adj = Y - theta (X - mean X), with theta = cov(X,Y)/var(X).
- X comes from before the experiment, so it cannot be affected by treatment, and the effect estimate stays unbiased. Only the noise drops.
- Variance reduction is roughly corr(X,Y)^2. Here it was **79.6%**, giving a CI 45% as wide. That is like running the test with about 5x the users.
- It does least for new users, who have little history. That is why the new-user segment stayed inconclusive.

## 5. Ratio metrics and the delta method (`stats.ratio_delta`)
- Saves per session = total saves / total sessions. We randomised **users**, not sessions. One user's sessions are alike (a heavy saver saves in all of them), so they are not independent.
- The naive test treats every session as independent. Its standard error comes out too small (2.2x here), and in A/A tests it shouted "significant" **20.1%** of the time instead of 5%.
- The delta method approximates the variance of a ratio of two per-user averages with a first-order Taylor expansion, keeping the user as the unit. It gave 4.7% in A/A tests.

## 6. Multiple testing and Benjamini-Hochberg (`stats.benjamini_hochberg`)
Run 10 segment tests at 5% and you expect some false wins by chance. BH sorts the p-values and compares the k-th smallest to (k/m) x q. It controls the **false discovery rate**, the expected share of your "wins" that are false. It is less strict than Bonferroni, which controls the chance of even one false win.

## 7. Peeking and mSPRT (`stats.msprt_lambda`, `always_valid_p`)
- If you check the p-value every day and stop at the first p < 0.05, you get many chances to be fooled. Over 20 looks the false-positive rate was **25.0%**, not 5%.
- mSPRT compares "there is an effect, of a size drawn from N(0, tau^2)" against "no effect" with a likelihood ratio Lambda. Stop when Lambda >= 1/alpha = 20. A result called Ville's inequality guarantees the false-positive rate stays at or below alpha however many times you look. In the A/A study it was **0.9%**.
- It costs power: 75.7% vs 94.5% for one planned look. Peeking freely is the benefit you pay for.
- Alpha-spending is the other option, but it needs the look schedule fixed in advance.

## 8. Heterogeneous effects and uplift (`uplift.py`)
- **Segment analysis:** run the same test inside each segment, then correct with BH. It is limited by smaller samples.
- **T-learner:** train model A on control users and model B on treatment users. Predicted uplift for a user = B(x) - A(x).
- **Qini curve:** rank users by predicted uplift, then plot the extra saves you gain as you target more of them. A diagonal line is random targeting.
- **Overfitting warning:** the in-sample Qini area was 2,145, but on held-out users it was 107. Always evaluate uplift models on data they were not trained on.

## 9. Novelty effects
Users click on new things because they are new. Here the daily lift fell from about +4.9% to about +1.0%. Fixes: run longer, look at the lift by day, compare new vs returning users, and keep a long-term holdout.

---

## 10 interview questions with answer outlines

1. **"Your A/B test shows +3% with p = 0.04. Do you ship?"**
   Check SRM first. Then check guardrails, novelty (lift by day), whether this was the pre-registered primary metric or one of many (multiple testing), practical significance versus the cost of the feature, and the CI width. Then decide, possibly with a holdout.
2. **"How does CUPED work, and why is it unbiased?"**
   It subtracts theta x (pre-period covariate minus its mean). The covariate comes from before treatment, so it is independent of assignment and its expected difference between arms is zero. Variance falls by about corr^2. In my project: 79.6%, giving a CI 45% as wide.
3. **"What is an SRM, and what would you do if you found one?"**
   A chi-square test on arm counts. With p < 0.001, stop analysing. Look for causes: assignment bugs, redirects, bot filtering applied unevenly, logging only after a treatment-only event. Fix the cause and rerun. Do not "adjust" the numbers.
4. **"Why can't you use a normal t-test on clicks per session?"**
   The unit of randomisation (user) is not the unit of analysis (session), and sessions within a user are correlated, so the variance is understated. Use the delta method or a user-level bootstrap. My A/A test: naive 20.1% false positives vs delta 4.7%.
5. **"A PM checks the dashboard daily and wants to stop when it's significant. What's the problem and the fix?"**
   Peeking inflates false positives (25% with 20 looks in my simulation). Fixes: a fixed horizon, alpha-spending with planned looks, or always-valid inference (mSPRT), which allows any number of looks for some loss of power.
6. **"How do you size an experiment?"**
   Baseline mean and sd (from pre-period data), the MDE that matters to the business, alpha and power, then n = 2(z+z)^2 sd^2/MDE^2. Mention CUPED shrinking sd, and traffic limits that set the run time. Run at least 1-2 full weeks to cover day-of-week effects.
7. **"You tested 20 segments and 3 are significant. What do you report?"**
   Correct for multiplicity (BH for FDR). Treat survivors as hypotheses and replicate them. Ask whether there is a plausible mechanism. My France result survived BH yet was noise by construction.
8. **"How would you find which users to target with a feature?"**
   Use uplift modelling (T-, X-, DR-learners, causal forests), which predicts the *difference* from treatment rather than the outcome itself. Evaluate with Qini or uplift curves on held-out data, and validate with a follow-up targeted experiment.
9. **"Your treatment lifts saves but slightly lowers sessions. How do you decide?"**
   Guardrails, an overall evaluation criterion (a weighted metric), the long-term value of each metric, CIs on both, whether the drop is statistically and practically meaningful, and a longer holdout to see the long-term effect.
10. **"How do you know your experimentation platform is trustworthy?"**
    Run A/A tests: false positives should match alpha (about 5%), p-values should be roughly uniform, and SRM checks should pass. I ran 1,000 A/A simulations. Correct methods gave 4.6-5.2%. The naive ratio test and peeking failed visibly.
