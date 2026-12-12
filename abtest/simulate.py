"""Synthetic consumer-app experiment simulator.

EVERYTHING HERE IS SYNTHETIC. No real Pinterest (or any company) data is used.
The goal is to produce data with the *shape* growth teams actually face:

- users with a pre-period engagement history (used later for CUPED),
- heavy-tailed outcomes (a few power users dominate the mean),
- ratio metrics (saves / sessions) where the unit of randomisation (user)
  is not the unit of analysis (session),
- heterogeneous treatment effects by segment (new vs returning, country, device),
- a novelty effect: the lift is bigger on day 1 and decays over the test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COUNTRIES = np.array(["IE", "UK", "DE", "FR", "US"])
COUNTRY_P = np.array([0.10, 0.25, 0.20, 0.15, 0.30])
DEVICES = np.array(["ios", "android", "web"])
DEVICE_P = np.array([0.40, 0.40, 0.20])


def simulate_experiment(
    n_users: int = 40_000,
    n_days: int = 14,
    base_lift: float = 0.03,
    novelty_lift: float = 0.06,
    novelty_halflife_days: float = 2.0,
    treat_share: float = 0.5,
    seed: int = 0,
    aa: bool = False,
) -> pd.DataFrame:
    """Simulate one user-level experiment table.

    Returns one row per user with:
      group (0 control / 1 treatment), segment columns, pre_sessions, pre_saves,
      sessions, saves, saves_per_user, plus a guardrail metric (hides).

    base_lift       long-run relative lift in saves per session for an average user
    novelty_lift    extra relative lift on day 0 that decays with the given half-life
    aa=True         forces a zero effect (A/A test) - used to validate methods.
    """
    rng = np.random.default_rng(seed)

    # --- user attributes -------------------------------------------------
    is_new = rng.random(n_users) < 0.30
    country = rng.choice(COUNTRIES, n_users, p=COUNTRY_P)
    device = rng.choice(DEVICES, n_users, p=DEVICE_P)
    group = (rng.random(n_users) < treat_share).astype(int)

    # Latent "how engaged is this person" - lognormal gives a heavy right tail.
    activity = rng.lognormal(mean=0.0, sigma=0.9, size=n_users)
    activity = np.where(is_new, activity * 0.5, activity)  # new users less active
    save_propensity = rng.beta(2, 8, n_users)  # base saves per session ~0.2

    # --- pre-period (2 weeks before the test, no treatment) --------------
    # New users have little history, so CUPED will help them less.
    pre_rate = activity * np.where(is_new, 0.3, 1.0)
    pre_sessions = rng.poisson(pre_rate * n_days)
    pre_saves = rng.binomial(pre_sessions, save_propensity)

    # --- heterogeneous treatment effect ----------------------------------
    # Relative lift multiplier per segment (documented so readers can check
    # whether the analysis recovers it).
    seg_mult = np.ones(n_users)
    seg_mult *= np.where(is_new, 2.0, 0.6)          # new users benefit far more
    seg_mult *= np.where(device == "web", 0.0, 1.0)  # feature not shipped on web
    seg_mult *= np.where(country == "DE", 0.5, 1.0)  # weaker in DE
    if aa:
        seg_mult[:] = 0.0

    # --- in-experiment period, day by day (for novelty decay) ------------
    sessions = np.zeros(n_users, dtype=int)
    saves = np.zeros(n_users, dtype=int)
    daily = []
    for d in range(n_days):
        novelty = novelty_lift * 0.5 ** (d / novelty_halflife_days)
        lift = (base_lift + novelty) * seg_mult * group
        s = rng.poisson(activity)
        p = np.clip(save_propensity * (1 + lift), 0, 1)
        sv = rng.binomial(s, p)
        sessions += s
        saves += sv
        daily.append((d, sv[group == 1].sum() / max(s[group == 1].sum(), 1),
                      sv[group == 0].sum() / max(s[group == 0].sum(), 1)))

    # Guardrail: "hides" (negative feedback). Small true increase in treatment
    # when not A/A, to give the readout something real to weigh.
    hide_p = 0.010 * (1 + (0.0 if aa else 0.02) * group)
    hides = rng.binomial(sessions, hide_p)

    df = pd.DataFrame(
        dict(
            user_id=np.arange(n_users),
            group=group,
            is_new=is_new.astype(int),
            country=country,
            device=device,
            pre_sessions=pre_sessions,
            pre_saves=pre_saves,
            sessions=sessions,
            saves=saves,
            hides=hides,
        )
    )
    df.attrs["daily"] = pd.DataFrame(daily, columns=["day", "treat_spsess", "ctrl_spsess"])
    return df


def simulate_daily_cumulative(n_per_day: int, n_days: int, effect: float, sd: float,
                              rng: np.random.Generator):
    """Fast streaming data for peeking simulations: returns per-arm arrays of
    daily new observations (shape n_days x n_per_day)."""
    c = rng.normal(0.0, sd, size=(n_days, n_per_day))
    t = rng.normal(effect, sd, size=(n_days, n_per_day))
    return c, t
