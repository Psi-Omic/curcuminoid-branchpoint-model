"""
Two diagnostic probes before drawing conclusions.

1. Can the model reproduce the observed curcuminoid profile AT ALL, anywhere
   in its parameter space? The first inversion fit badly; is that a bad
   starting guess, or a structural statement?

2. The allostery comparison at 100 uM starter is confounded: 100 uM is ABOVE
   the S50 of 46 uM, and above S50 cooperativity makes an enzyme FASTER, not
   slower. Katsuyama's argument is about behaviour at LOW substrate. Test it
   across the substrate range instead of at one point.
"""

import os
import numpy as np
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
from dataclasses import replace
from curcuminoid_model import (
    Params, steady_state_ratio, derivatives,
    iF, iP, iM, iDf, iDp, iCUR, iDMC, iBDMC, hill,
)
from scipy.integrate import solve_ivp
from analysis import TARGET_MOLAR, fit_error

frac = float(np.load("results/active_fraction.npy")[0])
BASE = replace(Params(), E_dcs=frac, E_curs=frac)


# ---------------------------------------------------------------------------
print("=" * 74)
print("PROBE 1: IS THE OBSERVED PROFILE REACHABLE ANYWHERE?")
print("=" * 74)

# 2-D scan: starter composition x the unmeasured DCS coumaroyl penalty
pen_grid = np.logspace(np.log10(0.2), np.log10(200), 40)   # include <1 (DCS
                                                           # PREFERRING coumaroyl)
frac_grid = np.linspace(0.005, 0.995, 60)

best = dict(err=1e9)
max_bdmc = 0.0
for pen in pen_grid:
    p = replace(BASE, dcs_P_penalty=float(pen))
    for f in frac_grid:
        r, _ = steady_state_ratio(p, 100.0 * f, 100.0 * (1 - f))
        e = fit_error(r)
        if r[2] > max_bdmc:
            max_bdmc = r[2]
        if e < best["err"]:
            best = dict(err=e, pen=pen, frac=f, ratio=r)

print(f"""
Scanned {len(pen_grid)} x {len(frac_grid)} = {len(pen_grid)*len(frac_grid)} combinations,
with the unmeasured DCS coumaroyl penalty ranging from {pen_grid[0]:.2f}x to {pen_grid[-1]:.0f}x
(the low end means DCS PREFERRING p-coumaroyl-CoA, which the paper rules out
but we include to bound the space).

Target molar fractions   : curcumin {TARGET_MOLAR[0]:.3f}  DMC {TARGET_MOLAR[1]:.3f}  BDMC {TARGET_MOLAR[2]:.3f}
Best achievable anywhere : curcumin {best['ratio'][0]:.3f}  DMC {best['ratio'][1]:.3f}  BDMC {best['ratio'][2]:.3f}
  at penalty {best['pen']:.2f}x, feruloyl fraction {best['frac']:.3f}
  residual {best['err']:.5f}

Highest BDMC fraction reachable anywhere in the scan: {max_bdmc:.3f}
Observed BDMC fraction:                              {TARGET_MOLAR[2]:.3f}
""")

if max_bdmc < TARGET_MOLAR[2]:
    print(f"""  => The model CANNOT reach the observed bisdemethoxycurcumin share.
     Ceiling is {max_bdmc:.3f} against an observed {TARGET_MOLAR[2]:.3f}.
     This is structural, not a fitting failure.""")
else:
    print("  => The observed BDMC share IS reachable somewhere in the space.")


# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("PROBE 2: WHY? THE DOUBLE PENALTY ON THE BDMC ROUTE")
print("=" * 74)
print(f"""
Bisdemethoxycurcumin needs p-coumaroyl-CoA at BOTH steps:
  DCS  : p-coumaroyl-CoA -> coumaroyl-diketide-CoA   (penalised, unmeasured)
  CURS : p-coumaroyl-CoA + that diketide -> BDMC     (Km 189 vs 18 uM)

Demethoxycurcumin needs it at only ONE step, so it can always be made via
the cheap feruloyl route at the other. Any penalty on p-coumaroyl-CoA is
therefore applied SQUARED to BDMC but only once to DMC.

Observed DMC:BDMC = {TARGET_MOLAR[1]/TARGET_MOLAR[2]:.2f} : 1   (roughly equal)
Model DMC:BDMC at best fit = {best['ratio'][1]/max(best['ratio'][2],1e-9):.2f} : 1

For the model to match, the two routes would have to be near-equally
accessible -- which contradicts the measured 10.5x CURS Km difference.
""")


# ---------------------------------------------------------------------------
print("=" * 74)
print("PROBE 3: ALLOSTERY, TESTED WHERE THE CLAIM ACTUALLY APPLIES")
print("=" * 74)
print(f"""
DCS S50 for feruloyl-CoA is {BASE.dcs_S50_F:.0f} uM. Above that, cooperativity makes
DCS FASTER than a hyperbolic enzyme; below it, slower. Katsuyama et al.'s
argument -- that cooperativity makes DCS back off and spare substrate for
CURS -- is a claim about the LOW-substrate regime only.

Saturation of DCS at each feruloyl-CoA level, n=1.8 vs n=1.0:
""")
print(f"{'[F] uM':>9s} {'n=1.8':>10s} {'n=1.0':>10s} {'ratio':>10s}  regime")
print("-" * 74)
for F in [5, 10, 20, 30, 46, 60, 100, 200]:
    s18 = hill(F, BASE.dcs_S50_F, 1.8)
    s10 = hill(F, BASE.dcs_S50_F, 1.0)
    regime = "DCS backs off" if s18 < s10 else "DCS runs harder"
    print(f"{F:9.0f} {s18:10.4f} {s10:10.4f} {s18/s10:10.3f}  {regime}")

print(f"""
So the claim is only testable below ~{BASE.dcs_S50_F:.0f} uM feruloyl-CoA. The earlier
run used 100 uM -- the wrong regime. Re-running the comparison across
starting concentrations:
""")

print(f"{'[F]0 uM':>9s} {'curcumin n=1.8':>16s} {'curcumin n=1.0':>16s} {'change':>10s}")
print("-" * 74)
rows = []
for F0 in [5, 10, 20, 30, 46, 60, 100, 200]:
    vals = {}
    for n in (1.8, 1.0):
        p = replace(BASE, dcs_hill=n, dcs_hill_P=n)
        y0 = np.zeros(8)
        y0[iF], y0[iM] = F0, 100.0
        sol = solve_ivp(derivatives, (0, 180.0), y0, args=(p, None),
                        method="LSODA", rtol=1e-9, atol=1e-11)
        vals[n] = sol.y[iCUR, -1]
    delta = (vals[1.8] - vals[1.0]) / vals[1.0] * 100 if vals[1.0] > 0 else np.nan
    rows.append((F0, vals[1.8], vals[1.0], delta))
    print(f"{F0:9.0f} {vals[1.8]:16.4f} {vals[1.0]:16.4f} {delta:+9.1f}%")

print(f"""
Reading: cooperativity HELPS curcumin yield above S50 and HURTS it below.
That is the opposite of a mechanism for sparing substrate at low
concentration -- at low [F] the cooperative enzyme makes LESS product, and
the feruloyl-CoA it spares is not converted by CURS either, because CURS
needs the diketide DCS failed to make.
""")

np.savez("results/probe_results.npz",
         allostery_rows=np.array(rows),
         best_ratio=best["ratio"], best_pen=best["pen"],
         best_frac=best["frac"], best_err=best["err"],
         max_bdmc=max_bdmc, target=TARGET_MOLAR)
print("Saved probe_results.npz")
