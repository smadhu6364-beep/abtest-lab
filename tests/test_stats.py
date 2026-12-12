import numpy as np
import pytest
from scipy import stats as ss

from abtest import stats as S
from abtest.simulate import simulate_experiment
from abtest.uplift import qini_curve, segment_table


def test_sample_size_and_mde_are_inverses():
    n = S.sample_size_per_arm(sd=10, mde_abs=0.5)
    assert S.mde(10, n) <= 0.5 + 1e-9
    assert S.mde(10, n - 1) > 0.5 - 1e-3
    assert abs(S.power_at(10, n, 0.5) - 0.8) < 0.01


def test_sample_size_known_value():
    # classic textbook: sd=1, d=0.2 -> ~393 per arm
    assert S.sample_size_per_arm(1, 0.2) == 393


def test_srm_flags_imbalance():
    assert S.srm_check(5000, 5000)[1] > 0.5
    assert S.srm_check(50_000, 51_000)[1] < 0.01


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    c, t = rng.normal(0, 1, 500), rng.normal(0.1, 2, 700)
    r = S.welch(c, t)
    ref = ss.ttest_ind(t, c, equal_var=False)
    assert r.p_value == pytest.approx(ref.pvalue, rel=1e-8)
    assert r.ci_low < r.effect < r.ci_high


def test_bootstrap_close_to_welch():
    rng = np.random.default_rng(2)
    c, t = rng.exponential(1, 3000), rng.exponential(1.1, 3000)
    lo, hi = S.bootstrap_ci(c, t, n_boot=1000)
    r = S.welch(c, t)
    assert abs(lo - r.ci_low) < 0.02 and abs(hi - r.ci_high) < 0.02


def test_cuped_unbiased_and_reduces_variance():
    rng = np.random.default_rng(3)
    x = rng.normal(10, 3, 20_000)
    y = x + rng.normal(0, 1, 20_000)
    g = rng.random(20_000) < 0.5
    y = y + 0.2 * g
    res, vr = S.cuped_test(y[~g], y[g], x[~g], x[g])
    raw = S.welch(y[~g], y[g])
    assert vr > 0.8
    assert res.se < raw.se
    assert abs(res.effect - 0.2) < 4 * res.se


def test_delta_method_matches_bootstrap():
    rng = np.random.default_rng(4)
    den = rng.poisson(5, 4000) + 1
    num = rng.binomial(den, rng.beta(2, 8, 4000))
    r, v = S.ratio_delta(num, den)
    boots = []
    for _ in range(400):
        i = rng.integers(0, 4000, 4000)
        boots.append(num[i].sum() / den[i].sum())
    assert np.sqrt(v) == pytest.approx(np.std(boots), rel=0.15)


def test_bh_against_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    rej, adj = S.benjamini_hochberg(p, 0.05)
    rej2, adj2, *_ = multipletests(p, 0.05, method="fdr_bh")
    assert (rej == rej2).all()
    assert np.allclose(adj, adj2)


def test_msprt_lambda_behaviour():
    assert S.msprt_lambda(0.0, 1.0, 1.0) < 1
    assert S.msprt_lambda(5.0, 1.0, 1.0) > 20
    p = S.always_valid_p([0.5, 3, 2, 25])
    assert (np.diff(p) <= 0).all() and p[-1] == pytest.approx(0.04)


def test_simulator_shapes_and_heavy_tail():
    df = simulate_experiment(n_users=5000, seed=1)
    assert len(df) == 5000 and set(df.group.unique()) == {0, 1}
    assert df.saves.max() > 10 * df.saves.mean()  # heavy tail
    assert np.corrcoef(df.pre_saves, df.saves)[0, 1] > 0.5  # CUPED-useful covariate


def test_segment_table_and_qini():
    df = simulate_experiment(n_users=4000, seed=2)
    tab = segment_table(df, "saves", "device")
    assert set(tab.segment) == {"device=ios", "device=android", "device=web"}
    rng = np.random.default_rng(0)
    frac, q, rand = qini_curve(df.saves.values, df.group.values, rng.random(len(df)))
    assert len(frac) == len(q) == len(rand) and frac[-1] == pytest.approx(1.0)
