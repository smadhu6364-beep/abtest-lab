"""A/A validation + peeking study. Writes reports/aa_results.json and charts.

Part 1: 1,000 A/A experiments from the simulator (true effect = 0). For each,
        run every method and count how often p < 0.05. A correct method should
        land near 5% (binomial 95% band for 1,000 sims: about 3.6%-6.4%).
Part 2: Peeking. 1,000 A/A streams, 20 interim looks. 'Stop at the first
        p < 0.05' vs mSPRT (stop when Lambda >= 1/alpha). Also checks mSPRT
        power on a real effect so we are honest about its cost.
"""
import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from abtest import stats as S                      # noqa: E402
from abtest.simulate import simulate_experiment    # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
N_SIMS, ALPHA = 1000, 0.05
t0 = time.time()

# ---------------------------- Part 1 ---------------------------------------
hits = {k: 0 for k in ["welch_saves", "cuped_saves", "delta_ratio", "naive_ratio", "srm"]}
for i in range(N_SIMS):
    df = simulate_experiment(n_users=8000, n_days=7, seed=10_000 + i, aa=True)
    c, t = df[df.group == 0], df[df.group == 1]
    hits["welch_saves"] += S.welch(c.saves, t.saves).p_value < ALPHA
    hits["cuped_saves"] += S.cuped_test(c.saves, t.saves, c.pre_saves, t.pre_saves)[0].p_value < ALPHA
    hits["delta_ratio"] += S.ratio_test_delta(c.saves, c.sessions, t.saves, t.sessions).p_value < ALPHA
    hits["naive_ratio"] += S.ratio_test_naive(c.saves, c.sessions, t.saves, t.sessions).p_value < ALPHA
    hits["srm"] += S.srm_check(len(c), len(t))[1] < ALPHA
fpr = {k: v / N_SIMS for k, v in hits.items()}
print("A/A false-positive rates:", fpr)

# ---------------------------- Part 2 ---------------------------------------
rng = np.random.default_rng(7)
LOOKS, N_PER_LOOK, SD = 20, 500, 1.0
TAU2 = 0.05 ** 2  # mixture prior scale ~ the effect size we care about (in sd units)


def run_stream(effect):
    c = rng.normal(0, SD, (LOOKS, N_PER_LOOK)).cumsum(0)    # running sums
    t = rng.normal(effect, SD, (LOOKS, N_PER_LOOK)).cumsum(0)
    n = N_PER_LOOK * np.arange(1, LOOKS + 1)
    diff = t.sum(1) / n - c.sum(1) / n
    var = 2 * SD ** 2 / n            # known-variance version (plug-in in practice)
    p_naive = 2 * (1 - __import__("scipy").stats.norm.cdf(np.abs(diff) / np.sqrt(var)))
    lam = np.array([S.msprt_lambda(d, v, TAU2) for d, v in zip(diff, var)])
    return p_naive, S.always_valid_p(lam)


naive_any = naive_final = msprt_any = 0
naive_curve = np.zeros(LOOKS)
for _ in range(N_SIMS):
    pn, pa = run_stream(0.0)
    naive_any += (pn < ALPHA).any()
    naive_final += pn[-1] < ALPHA
    msprt_any += (pa < ALPHA).any()
    naive_curve += np.minimum.accumulate(pn) < ALPHA
naive_curve /= N_SIMS

pow_fixed = pow_msprt = 0
EFFECT = 0.05
for _ in range(N_SIMS):
    pn, pa = run_stream(EFFECT)
    pow_fixed += pn[-1] < ALPHA
    pow_msprt += (pa < ALPHA).any()

peek = dict(looks=LOOKS, n_per_arm_final=LOOKS * N_PER_LOOK,
            fpr_naive_peeking=naive_any / N_SIMS, fpr_fixed_horizon=naive_final / N_SIMS,
            fpr_msprt_peeking=msprt_any / N_SIMS, effect_sd_units=EFFECT,
            power_fixed_horizon=pow_fixed / N_SIMS, power_msprt=pow_msprt / N_SIMS,
            tau=float(np.sqrt(TAU2)))
print("Peeking:", peek)

out = dict(n_sims=N_SIMS, aa_fpr=fpr, peeking=peek,
           naive_cumulative_fpr_by_look=naive_curve.round(4).tolist(),
           runtime_s=round(time.time() - t0, 1))
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/aa_results.json").write_text(json.dumps(out, indent=2))

# chart: FPR by method
fig, ax = plt.subplots(figsize=(7, 3.6))
labels = ["Welch\n(saves)", "CUPED\n(saves)", "Delta\n(ratio)", "Naive\n(ratio)",
          "Peeking\n(20 looks)", "mSPRT\n(20 looks)"]
vals = [fpr["welch_saves"], fpr["cuped_saves"], fpr["delta_ratio"], fpr["naive_ratio"],
        peek["fpr_naive_peeking"], peek["fpr_msprt_peeking"]]
cols = ["#4C72B0" if v <= 0.064 else "#C44E52" for v in vals]
ax.bar(labels, [v * 100 for v in vals], color=cols)
ax.axhline(5, color="k", ls="--", lw=1)
ax.axhspan(3.6, 6.4, color="grey", alpha=0.15, label="expected 95% band for 5%")
for i, v in enumerate(vals):
    ax.text(i, v * 100 + 0.4, f"{v*100:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("False-positive rate (%)")
ax.set_title(f"{N_SIMS:,} A/A tests: which methods keep their promise?")
ax.legend(loc="upper left", fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs/img/aa_fpr.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(1, LOOKS + 1), naive_curve * 100, marker="o", ms=3, color="#C44E52",
        label="stop at first p<0.05")
ax.axhline(peek["fpr_msprt_peeking"] * 100, color="#4C72B0", label="mSPRT (any look)")
ax.axhline(5, color="k", ls="--", lw=1)
ax.set_xlabel("Number of looks so far")
ax.set_ylabel("Cumulative false positives (%)")
ax.set_title("The peeking problem (A/A tests)")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs/img/peeking.png", dpi=150)
print("done in", out["runtime_s"], "s")
