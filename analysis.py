"""
Analyses on the DCS/CURS branch-point model.

  A. INVERSION   - what feruloyl-CoA : p-coumaroyl-CoA ratio does turmeric
                   need in order to produce its observed curcuminoid profile?
  B. ALLOSTERY   - does DCS cooperativity (Hill n=1.8) do what Katsuyama
                   et al. argue it does?
  C. SENSITIVITY - how much do the conclusions move across the one parameter
                   the source paper could not measure?

Run with: python3 analysis.py
"""

import os
import numpy as np
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
from dataclasses import replace
from curcuminoid_model import Params, steady_state_ratio, derivatives, iF, iP, iM, iDf, iDp, iCUR, iDMC, iBDMC
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# The target: curcuminoid composition of powdered turmeric
# ---------------------------------------------------------------------------
# Katsuyama 2009 quotes, from Hiserodt et al. 1996 (their ref 7), amounts of
# approximately 2%, 0.7% and 0.6% for curcumin, demethoxycurcumin and
# bisdemethoxycurcumin. Those are WEIGHT percentages. The model works in
# moles, so convert.
MW_CUR = 368.38   # C21H20O6
MW_DMC = 338.35   # C20H18O5
MW_BDMC = 308.33  # C19H16O4

_w = np.array([2.0, 0.7, 0.6])
_mol = _w / np.array([MW_CUR, MW_DMC, MW_BDMC])
TARGET_MOLAR = _mol / _mol.sum()


def fit_error(ratio_vec, target=TARGET_MOLAR):
    """Sum of squared differences between predicted and target molar fractions."""
    return float(np.sum((ratio_vec - target) ** 2))


# ---------------------------------------------------------------------------
# A. Inversion
# ---------------------------------------------------------------------------

def invert(p: Params, total_starter=100.0, n_grid=400, verbose=True):
    """
    Sweep the fraction of total starter pool that is feruloyl-CoA, and find
    which fraction reproduces the observed curcuminoid molar ratio.
    """
    fracs = np.linspace(0.001, 0.999, n_grid)
    ratios = np.zeros((n_grid, 3))
    errs = np.zeros(n_grid)

    for i, f in enumerate(fracs):
        F = total_starter * f
        P = total_starter * (1 - f)
        r, _ = steady_state_ratio(p, F, P)
        ratios[i] = r
        errs[i] = fit_error(r)

    best = int(np.argmin(errs))
    best_frac = fracs[best]
    best_ratio = ratios[best]
    FP = best_frac / (1 - best_frac)

    if verbose:
        print("=" * 74)
        print("A. INVERSION: WHAT PRECURSOR RATIO DOES THE OBSERVED PROFILE IMPLY?")
        print("=" * 74)
        print(f"""
Target (from Hiserodt 1996 via Katsuyama 2009):
  weight %%      curcumin {_w[0]:.1f}   DMC {_w[1]:.1f}   BDMC {_w[2]:.1f}
  molar frac    curcumin {TARGET_MOLAR[0]:.3f}  DMC {TARGET_MOLAR[1]:.3f}  BDMC {TARGET_MOLAR[2]:.3f}

Best fit:
  feruloyl-CoA fraction of starter pool = {best_frac:.3f}
  feruloyl-CoA : p-coumaroyl-CoA        = {FP:.2f} : 1
  predicted molar frac  curcumin {best_ratio[0]:.3f}  DMC {best_ratio[1]:.3f}  BDMC {best_ratio[2]:.3f}
  residual (SSD)                        = {errs[best]:.5f}
""")
    return dict(fracs=fracs, ratios=ratios, errs=errs,
                best_frac=best_frac, best_ratio=best_ratio, FP=FP,
                best_err=errs[best])


# ---------------------------------------------------------------------------
# B. Allostery
# ---------------------------------------------------------------------------

def allostery_test(p: Params, F0=100.0, P0=0.0, M0=100.0, t_end=180.0):
    """
    Katsuyama et al.'s argument, stated in their discussion:

      "In enzymes such as DCS, homotropic activation decreases their activity
       as the substrate concentration becomes lower more quickly than those
       exhibiting Michaelis-Menten-type kinetics. [...] The homotropic
       activation property of DCS will leave feruloyl-CoA to be consumed by
       CURS, whose activity increases after diketide-CoAs are synthesized."

    The testable content: with cooperative DCS, more feruloyl-CoA should
    survive for CURS, and more should end up as curcumin rather than stranded
    as unused diketide-CoA.

    We compare n=1.8 (reported) against n=1.0 (hypothetical non-cooperative
    DCS), holding everything else fixed INCLUDING the flux through DCS at
    saturating substrate, so the comparison isolates the curve SHAPE.
    """
    results = {}
    for label, n in [("cooperative (n=1.8)", 1.8),
                     ("non-cooperative (n=1.0)", 1.0)]:
        pn = replace(p, dcs_hill=n, dcs_hill_P=n)
        y0 = np.zeros(8)
        y0[iF], y0[iP], y0[iM] = F0, P0, M0
        sol = solve_ivp(derivatives, (0, t_end), y0, args=(pn, None),
                        method="LSODA", rtol=1e-9, atol=1e-11,
                        t_eval=np.linspace(0, t_end, 600))
        cur = sol.y[iCUR, -1]
        stranded = sol.y[iDf, -1] + sol.y[iDp, -1]
        leftover_F = sol.y[iF, -1]
        # efficiency: of all feruloyl units committed by DCS, what fraction
        # made it through to product rather than sitting as diketide?
        committed = cur + stranded
        eff = cur / committed if committed > 0 else 0.0
        results[label] = dict(sol=sol, curcumin=cur, stranded=stranded,
                              leftover_F=leftover_F, efficiency=eff)

    print("=" * 74)
    print("B. ALLOSTERY TEST: DOES DCS COOPERATIVITY DO WHAT THEY CLAIM?")
    print("=" * 74)
    print(f"""
Closed batch, {F0:.0f} uM feruloyl-CoA + {M0:.0f} uM malonyl-CoA, {t_end:.0f} min.
Comparing the reported Hill coefficient against a hypothetical n=1 DCS.

{'':28s} {'n=1.8':>12s} {'n=1.0':>12s} {'change':>12s}""")
    print("-" * 74)
    a = results["cooperative (n=1.8)"]
    b = results["non-cooperative (n=1.0)"]
    for key, name, fmt in [("curcumin", "curcumin formed (uM)", "{:12.3f}"),
                           ("stranded", "diketide stranded (uM)", "{:12.3f}"),
                           ("leftover_F", "feruloyl-CoA left (uM)", "{:12.3f}"),
                           ("efficiency", "flux-through efficiency", "{:12.3f}")]:
        va, vb = a[key], b[key]
        delta = (va - vb) / vb * 100 if vb else float("nan")
        print(f"{name:28s} " + fmt.format(va) + fmt.format(vb) +
              f" {delta:+11.1f}%")
    print()
    return results


# ---------------------------------------------------------------------------
# C. Sensitivity to the unmeasured parameter
# ---------------------------------------------------------------------------

def sensitivity(p: Params, penalties=(2, 5, 10.5, 20, 50, 100)):
    """
    The one number Katsuyama et al. could not measure is DCS's affinity for
    p-coumaroyl-CoA ("activity too low"). Everything about the BDMC branch
    depends on it. Sweep it and report how the inferred precursor ratio moves.
    """
    print("=" * 74)
    print("C. SENSITIVITY TO THE ONE UNMEASURED PARAMETER")
    print("=" * 74)
    print("""
DCS affinity for p-coumaroyl-CoA was never determined. The default assumes
the same 10.5x penalty CURS shows. Sweeping it:
""")
    print(f"{'DCS coumaroyl penalty':>24s} {'implied F:P':>14s} {'residual':>12s}")
    print("-" * 74)
    out = []
    for pen in penalties:
        pp = replace(p, dcs_P_penalty=float(pen))
        res = invert(pp, verbose=False, n_grid=200)
        out.append((pen, res["FP"], res["best_err"]))
        star = "  <- default" if abs(pen - p.dcs_P_penalty) < 1e-9 else ""
        print(f"{pen:>21.1f}x {res['FP']:>13.2f}:1 {res['best_err']:>12.5f}{star}")
    fps = [o[1] for o in out]
    print(f"""
Range of implied F:P across a 50-fold sweep of the unknown: {min(fps):.2f} to {max(fps):.2f}
Spread: {max(fps)/min(fps):.2f}x
""")
    return out


if __name__ == "__main__":
    frac = float(np.load("results/active_fraction.npy")[0])
    p = replace(Params(), E_dcs=frac, E_curs=frac)

    res = invert(p)
    allo = allostery_test(p)
    sens = sensitivity(p)

    np.savez("results/results.npz",
             fracs=res["fracs"], ratios=res["ratios"], errs=res["errs"],
             best_frac=res["best_frac"], FP=res["FP"],
             target=TARGET_MOLAR,
             sens=np.array(sens))
    print("Saved results.npz")
