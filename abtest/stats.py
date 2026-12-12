"""Core experiment statistics. Every function is small, pure and tested.

Conventions: arrays `c` = control, `t` = treatment. Effects are t - c.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Result:
    effect: float      # absolute difference (t - c)
    rel_effect: float  # effect / control mean
    se: float
    ci_low: float
    ci_high: float
    p_value: float


# ---------------------------------------------------------------------------
# 1. Power, MDE, sample size
# ---------------------------------------------------------------------------
def sample_size_per_arm(sd: float, mde_abs: float, alpha: float = 0.05,
                        power: float = 0.8) -> int:
    """Users per arm for a two-sided test of a difference in means.

    n = 2 * (z_{1-a/2} + z_{power})^2 * sd^2 / mde^2
    """
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    return int(np.ceil(2 * (za + zb) ** 2 * sd ** 2 / mde_abs ** 2))


def mde(sd: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute effect detectable with the given power (inverse of above)."""
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    return float((za + zb) * sd * np.sqrt(2 / n_per_arm))


def power_at(sd: float, n_per_arm: int, effect_abs: float, alpha: float = 0.05) -> float:
    """Probability of a significant result if the true effect is effect_abs."""
    za = stats.norm.ppf(1 - alpha / 2)
    se = sd * np.sqrt(2 / n_per_arm)
    return float(stats.norm.cdf(abs(effect_abs) / se - za))


# ---------------------------------------------------------------------------
# 2. Sample ratio mismatch
# ---------------------------------------------------------------------------
def srm_check(n_control: int, n_treat: int, expected_treat_share: float = 0.5):
    """Chi-square goodness-of-fit on arm counts. A tiny p (e.g. < 0.001) means
    the randomisation or logging is broken - do NOT trust the metric results."""
    total = n_control + n_treat
    expected = [total * (1 - expected_treat_share), total * expected_treat_share]
    chi2, p = stats.chisquare([n_control, n_treat], f_exp=expected)
    return float(chi2), float(p)


# ---------------------------------------------------------------------------
# 3. Difference in means: Welch t-test and bootstrap CI
# ---------------------------------------------------------------------------
def welch(c: np.ndarray, t: np.ndarray, alpha: float = 0.05) -> Result:
    """Welch t-test: does not assume equal variances. With large n the CLT makes
    it valid even for heavy-tailed data (we check this in the A/A study)."""
    c, t = np.asarray(c, float), np.asarray(t, float)
    diff = t.mean() - c.mean()
    vc, vt = c.var(ddof=1) / len(c), t.var(ddof=1) / len(t)
    se = np.sqrt(vc + vt)
    dof = (vc + vt) ** 2 / (vc ** 2 / (len(c) - 1) + vt ** 2 / (len(t) - 1))
    tcrit = stats.t.ppf(1 - alpha / 2, dof)
    p = 2 * stats.t.sf(abs(diff / se), dof)
    return Result(diff, diff / c.mean(), se, diff - tcrit * se, diff + tcrit * se, float(p))


def bootstrap_ci(c, t, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the difference in means (resample users)."""
    rng = np.random.default_rng(seed)
    c, t = np.asarray(c, float), np.asarray(t, float)
    # Resampling means via multinomial counts is memory-friendly for big n.
    mc = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=n_boot) @ c / len(c)
    mt = rng.multinomial(len(t), np.full(len(t), 1 / len(t)), size=n_boot) @ t / len(t)
    d = mt - mc
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


# ---------------------------------------------------------------------------
# 4. CUPED
# ---------------------------------------------------------------------------
def cuped_adjust(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Return Y_cuped = Y - theta * (X - mean(X)), theta = cov(X,Y)/var(X).

    X must be measured BEFORE treatment (pre-period), so it is independent of
    assignment and the adjustment cannot bias the effect - it only removes the
    part of Y's variance that X predicts. theta is pooled across both arms.
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1)
    return y - theta * (x - x.mean()), float(theta)


def cuped_test(y_c, y_t, x_c, x_t, alpha: float = 0.05):
    """Welch test on CUPED-adjusted outcomes. Returns (Result, variance reduction %)."""
    y = np.concatenate([y_c, y_t])
    x = np.concatenate([x_c, x_t])
    adj, _ = cuped_adjust(y, x)
    ac, at = adj[: len(y_c)], adj[len(y_c):]
    raw_var = np.var(y, ddof=1)
    var_red = 1 - np.var(adj, ddof=1) / raw_var
    res = welch(ac, at, alpha)
    # report the relative effect against the unadjusted control mean
    res.rel_effect = res.effect / np.mean(y_c)
    return res, float(var_red)


# ---------------------------------------------------------------------------
# 5. Ratio metrics: delta method vs naive
# ---------------------------------------------------------------------------
def ratio_delta(num: np.ndarray, den: np.ndarray):
    """Ratio R = sum(num)/sum(den) with per-user (num, den) pairs.

    Var(R) ~= (1/n) * [ var(N)/mu_D^2 - 2 mu_N cov(N,D)/mu_D^3 + mu_N^2 var(D)/mu_D^4 ]
    This treats the USER as the independent unit, which is how we randomised.
    """
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    mn, md = num.mean(), den.mean()
    vn, vd = num.var(ddof=1), den.var(ddof=1)
    cov = np.cov(num, den, ddof=1)[0, 1]
    var = (vn / md ** 2 - 2 * mn * cov / md ** 3 + mn ** 2 * vd / md ** 4) / n
    return float(mn / md), float(var)


def ratio_test_delta(num_c, den_c, num_t, den_t, alpha: float = 0.05) -> Result:
    rc, vc = ratio_delta(num_c, den_c)
    rt, vt = ratio_delta(num_t, den_t)
    diff, se = rt - rc, np.sqrt(vc + vt)
    z = stats.norm.ppf(1 - alpha / 2)
    p = 2 * stats.norm.sf(abs(diff / se))
    return Result(diff, diff / rc, float(se), diff - z * se, diff + z * se, float(p))


def ratio_test_naive(num_c, den_c, num_t, den_t, alpha: float = 0.05) -> Result:
    """WRONG ON PURPOSE: treats every session as independent (binomial SE on
    saves/sessions). Sessions from the same user are correlated, so this SE is
    too small and the false-positive rate goes above alpha."""
    def rate_se(num, den):
        n, d = np.sum(num), np.sum(den)
        r = n / d
        # per-session variance of a save count with mean r ~ Poisson-ish: r
        return r, r / d
    rc, vc = rate_se(num_c, den_c)
    rt, vt = rate_se(num_t, den_t)
    diff, se = rt - rc, np.sqrt(vc + vt)
    z = stats.norm.ppf(1 - alpha / 2)
    p = 2 * stats.norm.sf(abs(diff / se))
    return Result(diff, diff / rc, float(se), diff - z * se, diff + z * se, float(p))


# ---------------------------------------------------------------------------
# 6. Multiple testing: Benjamini-Hochberg
# ---------------------------------------------------------------------------
def benjamini_hochberg(pvals, q: float = 0.05):
    """Return (reject mask, adjusted p-values). Controls the expected share of
    false discoveries among the results you call significant (FDR)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    # enforce monotonicity from the largest rank down
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(adj_sorted, 0, 1)
    return adj <= q, adj


# ---------------------------------------------------------------------------
# 7. Sequential testing: mSPRT (always-valid p-values)
# ---------------------------------------------------------------------------
def msprt_lambda(diff: float, var_diff: float, tau2: float) -> float:
    """Mixture SPRT statistic for a difference in means with a N(0, tau2) prior
    on the true effect (Johari et al., 2017 'Peeking at A/B tests').

    Lambda = sqrt(V/(V+tau2)) * exp( tau2 * diff^2 / (2 V (V+tau2)) ),
    V = Var(diff). Stopping the first time Lambda >= 1/alpha keeps the
    false-positive rate <= alpha no matter how often you look.
    """
    v = var_diff
    return float(np.sqrt(v / (v + tau2)) * np.exp(tau2 * diff ** 2 / (2 * v * (v + tau2))))


def always_valid_p(lambdas) -> np.ndarray:
    """Running always-valid p-value: p_n = min(1, 1 / max_{k<=n} Lambda_k)."""
    lam = np.maximum.accumulate(np.asarray(lambdas, float))
    return np.minimum(1.0, 1.0 / lam)
