"""Full analysis of one fictional launch: 'Related Pins carousel on the home feed'.
Writes reports/results.json, reports/segments.csv and charts to docs/img/.
All data is synthetic (see abtest/simulate.py)."""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from abtest import stats as S                                   # noqa: E402
from abtest.simulate import simulate_experiment                 # noqa: E402
from abtest.uplift import qini_curve, qini_coefficient, segment_table, t_learner  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMG = ROOT / "docs/img"
IMG.mkdir(parents=True, exist_ok=True)
R = {}

df = simulate_experiment(n_users=40_000, n_days=14, seed=42)
c, t = df[df.group == 0], df[df.group == 1]

# 0. Design: what could this test detect? (sd from pre-period, as you would before launch)
sd_pre = df.pre_saves.std()
R["design"] = dict(n_per_arm=int(len(df) / 2), sd_pre_saves=sd_pre,
                   mde_abs=S.mde(sd_pre, len(df) // 2),
                   mde_rel=S.mde(sd_pre, len(df) // 2) / df.pre_saves.mean(),
                   n_needed_for_2pct=S.sample_size_per_arm(sd_pre, 0.02 * df.pre_saves.mean()))

# 1. SRM
chi2, p = S.srm_check(len(c), len(t))
R["srm"] = dict(n_control=len(c), n_treat=len(t), chi2=chi2, p=p)

# 2. Primary: saves per user, Welch + bootstrap
w = S.welch(c.saves, t.saves)
R["welch_saves"] = w.__dict__
R["bootstrap_ci_saves"] = S.bootstrap_ci(c.saves.values, t.saves.values, n_boot=2000)

# 3. CUPED
cu, vr = S.cuped_test(c.saves.values, t.saves.values, c.pre_saves.values, t.pre_saves.values)
R["cuped_saves"] = cu.__dict__
R["cuped_variance_reduction"] = vr
R["cuped_ci_width_ratio"] = (cu.ci_high - cu.ci_low) / (w.ci_high - w.ci_low)

# 4. Ratio metric: saves per session
d = S.ratio_test_delta(c.saves, c.sessions, t.saves, t.sessions)
nv = S.ratio_test_naive(c.saves, c.sessions, t.saves, t.sessions)
R["ratio_delta"], R["ratio_naive"] = d.__dict__, nv.__dict__

# 5. Guardrails
g_hide = S.ratio_test_delta(c.hides, c.sessions, t.hides, t.sessions)
g_sess = S.cuped_test(c.sessions.values, t.sessions.values, c.pre_sessions.values, t.pre_sessions.values)[0]
R["guard_hides_per_session"], R["guard_sessions"] = g_hide.__dict__, g_sess.__dict__

# 6. Segments + BH (on CUPED-adjusted saves: same estimand, less noise)
df["saves_cuped"], _ = S.cuped_adjust(df.saves.values, df.pre_saves.values)
seg = pd.concat([segment_table(df, "saves_cuped", b) for b in ["is_new", "device", "country"]])
rej, adj = S.benjamini_hochberg(seg.p_value.values, 0.05)
seg["p_bh"], seg["sig_bh"] = adj, rej
seg["sig_raw"] = seg.p_value < 0.05
seg.to_csv(ROOT / "reports/segments.csv", index=False)
R["segments_sig_raw"], R["segments_sig_bh"] = int(seg.sig_raw.sum()), int(seg.sig_bh.sum())

# 7. Novelty
daily = df.attrs["daily"]
daily["rel_lift"] = daily.treat_spsess / daily.ctrl_spsess - 1
R["novelty_day0_lift"], R["novelty_last3_lift"] = float(daily.rel_lift.iloc[0]), float(daily.rel_lift.iloc[-3:].mean())

# 8. Uplift (T-learner), honest held-out evaluation
rng = np.random.default_rng(0)
is_train = rng.random(len(df)) < 0.5
tr, te = df[is_train], df[~is_train]
up_te = t_learner(tr, te, "saves")
up_tr = t_learner(tr, tr, "saves")
f_te, q_te, r_te = qini_curve(te.saves.values, te.group.values, up_te)
f_tr, q_tr, r_tr = qini_curve(tr.saves.values, tr.group.values, up_tr)
R["qini_train"] = qini_coefficient(f_tr, q_tr, r_tr)
R["qini_test"] = qini_coefficient(f_te, q_te, r_te)
te = te.assign(uplift=up_te)
R["uplift_mean_by_segment_test"] = {
    "new": float(te[te.is_new == 1].uplift.mean()), "returning": float(te[te.is_new == 0].uplift.mean()),
    "web": float(te[te.device == "web"].uplift.mean()), "app": float(te[te.device != "web"].uplift.mean())}

(ROOT / "reports/results.json").write_text(json.dumps(R, indent=2, default=float))

# ---------------------------- charts --------------------------------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)

# CI comparison
fig, ax = plt.subplots(figsize=(7, 2.8))
rows = [("Welch (raw)", w), ("CUPED", cu)]
for i, (lab, r) in enumerate(rows):
    ax.errorbar(r.rel_effect * 100, i, xerr=[[(r.effect - r.ci_low) / c.saves.mean() * 100],
                [(r.ci_high - r.effect) / c.saves.mean() * 100]], fmt="o", capsize=5,
                color=["#8C8C8C", "#4C72B0"][i])
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("Lift in saves per user (%), 95% CI")
ax.set_title(f"CUPED cuts variance by {vr*100:.0f}% -> narrower CI")
ax.set_ylim(-0.7, 1.7); style(ax); fig.tight_layout(); fig.savefig(IMG / "cuped_ci.png", dpi=150)

# Novelty
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(daily.day + 1, daily.rel_lift * 100, marker="o", color="#4C72B0")
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("Day of experiment"); ax.set_ylabel("Lift in saves/session (%)")
ax.set_title("Novelty effect: lift decays after launch"); style(ax)
fig.tight_layout(); fig.savefig(IMG / "novelty.png", dpi=150)

# Segments forest
s = seg.reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 4))
cm = c.saves.mean()
for i, r in s.iterrows():
    col = "#4C72B0" if r.sig_bh else "#8C8C8C"
    ax.errorbar(r.effect / cm * 100, i, xerr=[[(r.effect - r.ci_low) / cm * 100], [(r.ci_high - r.effect) / cm * 100]],
                fmt="o", color=col, capsize=3)
ax.set_yticks(range(len(s)), s.segment); ax.invert_yaxis(); ax.axvline(0, color="k", lw=1)
ax.set_xlabel("Lift in saves per user (% of overall control mean), 95% CI")
ax.set_title("Segment effects (blue = significant after Benjamini-Hochberg)"); style(ax)
fig.tight_layout(); fig.savefig(IMG / "segments.png", dpi=150)

# Qini
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(f_tr * 100, q_tr, color="#C44E52", ls=":", label=f"train (in-sample), area={R['qini_train']:.0f}")
ax.plot(f_te * 100, q_te, color="#4C72B0", label=f"held-out test, area={R['qini_test']:.0f}")
ax.plot(f_te * 100, r_te, color="k", ls="--", lw=1, label="random targeting (test)")
ax.set_xlabel("% of users targeted (highest predicted uplift first)"); ax.set_ylabel("Incremental saves")
ax.set_title("T-learner Qini curve: in-sample flatters the model"); ax.legend(frameon=False, fontsize=8); style(ax)
fig.tight_layout(); fig.savefig(IMG / "qini.png", dpi=150)

print(json.dumps({k: R[k] for k in ["srm", "cuped_variance_reduction", "cuped_ci_width_ratio",
                                     "segments_sig_raw", "segments_sig_bh", "qini_train", "qini_test"]},
                 indent=1, default=float))
