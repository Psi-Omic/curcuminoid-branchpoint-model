"""
Constrained fit + figures.

The free scan found the observed BDMC share is reachable only when DCS is
given a PREFERENCE for p-coumaroyl-CoA -- which Katsuyama et al. explicitly
exclude ("DCS preferred feruloyl-CoA as a starter substrate and could accept
p-coumaroyl-CoA but at a lower efficiency"). So the meaningful question is
what the model can do SUBJECT TO that constraint.
"""

import os
import numpy as np
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from curcuminoid_model import Params, steady_state_ratio, derivatives, hill, iF, iM, iCUR
from scipy.integrate import solve_ivp
from analysis import TARGET_MOLAR, fit_error

frac = float(np.load("results/active_fraction.npy")[0])
BASE = replace(Params(), E_dcs=frac, E_curs=frac)

INK = "#1b1b1b"
C_CUR, C_DMC, C_BDMC = "#C8102E", "#E8A33D", "#4C6EF5"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

# ---------------------------------------------------------------------------
# Constrained scan: DCS must prefer feruloyl-CoA (penalty >= 1)
# ---------------------------------------------------------------------------
pen_grid = np.logspace(0, np.log10(200), 45)      # >= 1x
frac_grid = np.linspace(0.005, 0.995, 80)

best = dict(err=1e9)
max_bdmc_constrained = 0.0
for pen in pen_grid:
    p = replace(BASE, dcs_P_penalty=float(pen))
    for f in frac_grid:
        r, _ = steady_state_ratio(p, 100.0 * f, 100.0 * (1 - f))
        max_bdmc_constrained = max(max_bdmc_constrained, r[2])
        e = fit_error(r)
        if e < best["err"]:
            best = dict(err=e, pen=pen, frac=f, ratio=r)

print("=" * 74)
print("CONSTRAINED FIT (DCS prefers feruloyl-CoA, as the paper reports)")
print("=" * 74)
print(f"""
Best achievable      : curcumin {best['ratio'][0]:.3f}  DMC {best['ratio'][1]:.3f}  BDMC {best['ratio'][2]:.3f}
Observed             : curcumin {TARGET_MOLAR[0]:.3f}  DMC {TARGET_MOLAR[1]:.3f}  BDMC {TARGET_MOLAR[2]:.3f}
  at DCS penalty {best['pen']:.2f}x, feruloyl fraction {best['frac']:.3f}
  => implied feruloyl-CoA : p-coumaroyl-CoA = {best['frac']/(1-best['frac']):.2f} : 1

Max BDMC share reachable under the constraint : {max_bdmc_constrained:.3f}
Observed BDMC share                           : {TARGET_MOLAR[2]:.3f}
BDMC shortfall at best fit                    : {TARGET_MOLAR[2]/max(best['ratio'][2],1e-9):.1f}x too low

Observed DMC:BDMC = {TARGET_MOLAR[1]/TARGET_MOLAR[2]:.2f}:1
Model  DMC:BDMC   = {best['ratio'][1]/max(best['ratio'][2],1e-9):.2f}:1
""")

# ---------------------------------------------------------------------------
# FIGURE 1 — the product-ratio landscape and the gap
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

ax = axes[0]
fr = np.linspace(0.01, 0.99, 250)
p_best = replace(BASE, dcs_P_penalty=float(best["pen"]))
curves = np.array([steady_state_ratio(p_best, 100 * f, 100 * (1 - f))[0] for f in fr])
ax.plot(fr, curves[:, 0], color=C_CUR, lw=2, label="curcumin")
ax.plot(fr, curves[:, 1], color=C_DMC, lw=2, label="demethoxycurcumin")
ax.plot(fr, curves[:, 2], color=C_BDMC, lw=2, label="bisdemethoxycurcumin")
for val, col in zip(TARGET_MOLAR, [C_CUR, C_DMC, C_BDMC]):
    ax.axhline(val, color=col, ls=":", lw=1.2, alpha=0.75)
ax.axvline(best["frac"], color=INK, ls="--", lw=1, alpha=0.5)
ax.set_xlabel("feruloyl-CoA fraction of starter pool")
ax.set_ylabel("product molar fraction")
ax.set_title("Predicted vs observed (dotted) composition", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, 1)

ax = axes[1]
x = np.arange(3)
w = 0.38
ax.bar(x - w/2, TARGET_MOLAR, w, color=[C_CUR, C_DMC, C_BDMC],
       alpha=0.95, label="observed in turmeric")
ax.bar(x + w/2, best["ratio"], w, color=[C_CUR, C_DMC, C_BDMC],
       alpha=0.42, hatch="///", edgecolor="white", label="model, best fit")
ax.set_xticks(x)
ax.set_xticklabels(["curcumin", "DMC", "BDMC"])
ax.set_ylabel("molar fraction")
ax.set_title("The bisdemethoxycurcumin gap", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8)
ax.annotate(f"{TARGET_MOLAR[2]/max(best['ratio'][2],1e-9):.1f}x\nshortfall",
            xy=(2 + w/2, best["ratio"][2]), xytext=(2.05, 0.30),
            fontsize=8, ha="center",
            arrowprops=dict(arrowstyle="->", color=INK, lw=1))
fig.suptitle("In vitro kinetics cannot reproduce the curcuminoid profile of turmeric",
             fontsize=11.5, x=0.012, ha="left", weight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("figures/fig1_ratio_gap.png", dpi=190)
print("wrote fig1_ratio_gap.png")

# ---------------------------------------------------------------------------
# FIGURE 2 — the allostery test
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

ax = axes[0]
s = np.linspace(0.5, 200, 400)
ax.plot(s, [hill(v, BASE.dcs_S50_F, 1.8) for v in s], color=C_CUR, lw=2,
        label="n = 1.8 (reported)")
ax.plot(s, [hill(v, BASE.dcs_S50_F, 1.0) for v in s], color=INK, lw=1.6,
        ls="--", label="n = 1.0 (hypothetical)")
ax.axvline(BASE.dcs_S50_F, color=INK, lw=1, alpha=0.35)
ax.annotate("S50 = 46 µM", xy=(BASE.dcs_S50_F, 0.06), xytext=(62, 0.10),
            fontsize=8, arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
ax.fill_between(s, 0, 1, where=(s < BASE.dcs_S50_F), color="#C8102E", alpha=0.055)
ax.text(20, 0.90, "DCS slower\nthan hyperbolic", fontsize=8, ha="center", color=C_CUR)
ax.set_xlabel("feruloyl-CoA (µM)")
ax.set_ylabel("DCS fractional saturation")
ax.set_title("Where cooperativity changes the rate", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right")

ax = axes[1]
rows = np.load("results/probe_results.npz")["allostery_rows"]
F0s, c18, c10, delta = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
cols = [C_CUR if d < 0 else "#2E7D32" for d in delta]
ax.bar(range(len(F0s)), delta, color=cols, alpha=0.85)
ax.axhline(0, color=INK, lw=1)
ax.axvline(4, color=INK, ls="--", lw=1, alpha=0.4)
ax.set_xticks(range(len(F0s)))
ax.set_xticklabels([f"{int(f)}" for f in F0s])
ax.set_xlabel("starting feruloyl-CoA (µM)")
ax.set_ylabel("change in curcumin yield (%)")
ax.set_title("Effect of cooperativity on curcumin produced", fontsize=10, loc="left")
ax.text(1.5, -55, "below S50:\ncooperativity\nCOSTS yield", fontsize=8,
        ha="center", color=C_CUR)
ax.set_ylim(-85, 28)
ax.text(6.0, 18, "above S50: helps", fontsize=8, ha="center", color="#2E7D32")
fig.suptitle("DCS cooperativity does not spare substrate at low concentration",
             fontsize=11.5, x=0.012, ha="left", weight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("figures/fig2_allostery.png", dpi=190)
print("wrote fig2_allostery.png")

# ---------------------------------------------------------------------------
# FIGURE 3 — sensitivity to the unmeasured parameter
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.0))
pens = np.logspace(0, np.log10(200), 30)
fps, errs, bdmcs = [], [], []
for pen in pens:
    p = replace(BASE, dcs_P_penalty=float(pen))
    bb = dict(err=1e9)
    for f in frac_grid:
        r, _ = steady_state_ratio(p, 100 * f, 100 * (1 - f))
        e = fit_error(r)
        if e < bb["err"]:
            bb = dict(err=e, f=f, r=r)
    fps.append(bb["f"] / (1 - bb["f"]))
    errs.append(bb["err"])
    bdmcs.append(bb["r"][2])

ax.semilogx(pens, fps, color=C_CUR, lw=2, label="implied feruloyl : coumaroyl")
ax.set_xlabel("DCS penalty on p-coumaroyl-CoA (unmeasured, ×)")
ax.set_ylabel("implied precursor ratio (F:P)", color=C_CUR)
ax.tick_params(axis="y", labelcolor=C_CUR)
ax2 = ax.twinx()
ax2.semilogx(pens, bdmcs, color=C_BDMC, lw=2, ls="--", label="BDMC fraction")
ax2.axhline(TARGET_MOLAR[2], color=C_BDMC, ls=":", lw=1.4)
ax2.set_ylabel("best-fit BDMC molar fraction", color=C_BDMC)
ax2.tick_params(axis="y", labelcolor=C_BDMC)
ax2.spines["right"].set_visible(True)
ax2.set_ylim(0, 0.245)
ax2.text(1.4, TARGET_MOLAR[2] - 0.022, "observed BDMC — never reached",
         fontsize=8, color=C_BDMC)
ax.set_title("The gap survives the one unmeasured parameter",
             fontsize=11, loc="left", weight="bold", pad=12)
fig.tight_layout()
fig.savefig("figures/fig3_sensitivity.png", dpi=190)
print("wrote fig3_sensitivity.png")

np.savez("results/final_results.npz",
         best_ratio=best["ratio"], best_pen=best["pen"], best_frac=best["frac"],
         best_err=best["err"], max_bdmc=max_bdmc_constrained,
         target=TARGET_MOLAR, pens=pens, fps=fps, bdmcs=bdmcs)
print("\nSaved final_results.npz")
