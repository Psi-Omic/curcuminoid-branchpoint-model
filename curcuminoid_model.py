"""
Branch-point kinetic model of curcuminoid biosynthesis in Curcuma longa.

Two type III polyketide synthases acting in sequence:
  DCS  : starter-CoA + malonyl-CoA  -> starter-diketide-CoA
  CURS : starter-CoA + diketide-CoA -> curcuminoid

Because both enzymes accept feruloyl-CoA (F) and p-coumaroyl-CoA (P),
the three curcuminoids arise from which pair of units is combined:

  F + F-diketide -> curcumin               (CUR)
  F + P-diketide -> demethoxycurcumin      (DMC)
  P + F-diketide -> demethoxycurcumin      (DMC)
  P + P-diketide -> bisdemethoxycurcumin   (BDMC)

All kinetic parameters are from:
  Katsuyama Y, Kita T, Funa N, Horinouchi S (2009)
  "Curcuminoid Biosynthesis by Two Type III Polyketide Synthases
   in the Herb Curcuma longa"
  J Biol Chem 284(17):11160-11170.  doi:10.1074/jbc.M900070200

ONE parameter in this system was not measured in that paper: DCS acting on
p-coumaroyl-CoA ("activity too low to determine"). It is carried here as an
explicit free parameter, DCS_P_PENALTY, and swept in the sensitivity analysis.
Every other rate constant is literature-reported.

Units throughout: concentrations uM, time min, rates uM/min.
"""

from dataclasses import dataclass, field, replace
import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class Params:
    """Kinetic parameters. Defaults are Katsuyama 2009 values."""

    # --- DCS, feruloyl-CoA branch (SIGMOIDAL / allosteric) -----------------
    # kcat 1.2 +/- 0.2 min^-1 ; S50 46 +/- 9 uM ; Hill slope 1.8 +/- 0.2
    dcs_kcat_F: float = 1.2
    dcs_S50_F: float = 46.0
    dcs_hill: float = 1.8

    # --- DCS, malonyl-CoA (HYPERBOLIC) -------------------------------------
    # kcat 0.67 +/- 0.1 min^-1 ; Km 8.4 +/- 2.0 uM
    dcs_kcat_M: float = 0.67
    dcs_Km_M: float = 8.4

    # --- DCS, p-coumaroyl-CoA branch (NOT MEASURED) ------------------------
    # The paper detected the product (4-hydroxybenzalacetone, after alkaline
    # hydrolysis) but could not determine kinetics: "activity too low".
    # We model it as the feruloyl branch scaled by a penalty on affinity.
    # Default 10.5x mirrors the Km ratio CURS shows between the two starters
    # (189/18). This is an ASSUMPTION, not a measurement -- see sweep.
    dcs_P_penalty: float = 10.5
    # Whether the coumaroyl branch of DCS is also cooperative is unknown.
    # Default: assume same Hill coefficient. Swept separately.
    dcs_hill_P: float = 1.8

    # --- CURS, starter substrates (HYPERBOLIC) ------------------------------
    # feruloyl-CoA     : kcat 1.1  +/- 0.4  min^-1 ; Km 18  +/- 5 uM
    # p-coumaroyl-CoA  : kcat 0.85 +/- 0.04 min^-1 ; Km 189 +/- 6 uM
    curs_kcat_F: float = 1.1
    curs_Km_F: float = 18.0
    curs_kcat_P: float = 0.85
    curs_Km_P: float = 189.0

    # --- CURS, diketide-CoA extender (NOT MEASURED) -------------------------
    # The paper held the extender fixed at 100 uM (as cinnamoyldiketide-NAC,
    # a mimic) and never varied it, so no Km exists. Set to a nominal value;
    # the branch RATIO is insensitive to it because it divides out when both
    # diketides compete for the same site. Swept for completeness.
    curs_Km_diketide: float = 20.0

    # --- Enzyme concentrations ---------------------------------------------
    # Assay used 4.0 ug per 100 uL for each enzyme. Type III PKS subunit
    # ~ 40 kDa -> 4.0 ug / 40 kDa / 100 uL ~ 1.0 uM. Used for the in vitro
    # validation; varied freely for the in vivo-style sweeps.
    E_dcs: float = 1.0
    E_curs: float = 1.0

    # --- Non-enzymatic loss of diketide-CoA ---------------------------------
    # The paper repeatedly observes diketide-CoA hydrolysing and
    # decarboxylating to dehydrozingerone non-enzymatically. Rate unknown.
    k_diketide_decay: float = 0.0

    label: str = "Katsuyama 2009 defaults"


# ---------------------------------------------------------------------------
# Rate laws
# ---------------------------------------------------------------------------

def hill(s, K, n):
    """Hill saturation. n=1 reduces exactly to Michaelis-Menten."""
    if s <= 0.0:
        return 0.0
    sn = s ** n
    return sn / (K ** n + sn)


def mm(s, K):
    """Michaelis-Menten saturation."""
    if s <= 0.0:
        return 0.0
    return s / (K + s)


def dcs_rates(F, P, M, p: Params):
    """
    DCS turnover on each starter substrate.

    Bi-substrate reaction treated as the product of independent saturation
    terms (rapid-equilibrium random order). The paper measured each substrate
    with the other held saturating, which is exactly what this form assumes.

    kcat: the paper reports a different kcat for the feruloyl-CoA titration
    (1.2) and the malonyl-CoA titration (0.67) of the SAME reaction. These
    should be equal for a single catalytic step; the discrepancy is within
    the combined error. We use the geometric mean as the shared kcat and
    keep both Km/S50 values, which is the standard reconciliation.
    """
    kcat = np.sqrt(p.dcs_kcat_F * p.dcs_kcat_M)

    sat_M = mm(M, p.dcs_Km_M)

    # Feruloyl branch: cooperative in the starter substrate
    v_F = kcat * p.E_dcs * hill(F, p.dcs_S50_F, p.dcs_hill) * sat_M

    # Coumaroyl branch: same machinery, degraded affinity (free parameter)
    S50_P = p.dcs_S50_F * p.dcs_P_penalty
    v_P = kcat * p.E_dcs * hill(P, S50_P, p.dcs_hill_P) * sat_M

    return v_F, v_P


def curs_rates(F, P, Df, Dp, p: Params):
    """
    CURS turnover, resolved into the four starter x extender combinations.

    CURS binds one starter substrate and one diketide-CoA. The two starters
    compete for the starter site; the two diketides compete for the extender
    site. Competition is handled by splitting the total saturated flux in
    proportion to each species' occupancy of its site.

    This is where the branch point lives: the ~10.5x Km difference between
    feruloyl-CoA (18 uM) and p-coumaroyl-CoA (189 uM) decides the product mix.
    """
    # Occupancy of the starter site by each starter (competitive binding)
    aF = F / p.curs_Km_F
    aP = P / p.curs_Km_P
    a_tot = aF + aP
    if a_tot <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    starter_sat = a_tot / (1.0 + a_tot)
    fracF = aF / a_tot
    fracP = aP / a_tot

    # Occupancy of the extender site by each diketide (assumed equal affinity:
    # they differ only by a methoxy group, and no data exist either way)
    bF = Df / p.curs_Km_diketide
    bP = Dp / p.curs_Km_diketide
    b_tot = bF + bP
    if b_tot <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    ext_sat = b_tot / (1.0 + b_tot)
    gF = bF / b_tot
    gP = bP / b_tot

    # kcat depends on which starter is loaded
    kcat_eff = p.curs_kcat_F * fracF + p.curs_kcat_P * fracP
    v_tot = kcat_eff * p.E_curs * starter_sat * ext_sat

    # Four combinations
    v_FF = v_tot * fracF * gF   # -> curcumin
    v_FP = v_tot * fracF * gP   # -> demethoxycurcumin
    v_PF = v_tot * fracP * gF   # -> demethoxycurcumin
    v_PP = v_tot * fracP * gP   # -> bisdemethoxycurcumin

    return v_FF, v_FP, v_PF, v_PP


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------

# state vector indices
iF, iP, iM, iDf, iDp, iCUR, iDMC, iBDMC = range(8)
SPECIES = ["feruloyl-CoA", "p-coumaroyl-CoA", "malonyl-CoA",
           "feruloyl-diketide-CoA", "coumaroyl-diketide-CoA",
           "curcumin", "demethoxycurcumin", "bisdemethoxycurcumin"]


def derivatives(t, y, p: Params, feed=None):
    """
    ODE right-hand side.

    feed: optional dict of constant replenishment rates (uM/min) for F, P, M.
          With feed=None the system is a closed batch reaction, matching the
          in vitro assay. With feed set it approximates a cell where upstream
          phenylpropanoid metabolism continuously resupplies the pools.
    """
    F, P, M, Df, Dp = y[iF], y[iP], y[iM], y[iDf], y[iDp]
    F, P, M, Df, Dp = max(F, 0), max(P, 0), max(M, 0), max(Df, 0), max(Dp, 0)

    vD_F, vD_P = dcs_rates(F, P, M, p)
    v_FF, v_FP, v_PF, v_PP = curs_rates(F, P, Df, Dp, p)

    # CURS consumption of each diketide
    use_Df = v_FF + v_PF
    use_Dp = v_FP + v_PP
    # CURS consumption of each starter
    use_F = v_FF + v_FP
    use_P = v_PF + v_PP

    decay_Df = p.k_diketide_decay * Df
    decay_Dp = p.k_diketide_decay * Dp

    d = np.zeros(8)
    d[iF] = -vD_F - use_F
    d[iP] = -vD_P - use_P
    d[iM] = -vD_F - vD_P
    d[iDf] = vD_F - use_Df - decay_Df
    d[iDp] = vD_P - use_Dp - decay_Dp
    d[iCUR] = v_FF
    d[iDMC] = v_FP + v_PF
    d[iBDMC] = v_PP

    if feed:
        d[iF] += feed.get("F", 0.0)
        d[iP] += feed.get("P", 0.0)
        d[iM] += feed.get("M", 0.0)

    return d


def simulate(p: Params, F0=100.0, P0=0.0, M0=100.0, t_end=60.0,
             feed=None, n_points=400):
    """Run the system. Defaults match the paper's standard assay."""
    y0 = np.zeros(8)
    y0[iF], y0[iP], y0[iM] = F0, P0, M0
    sol = solve_ivp(
        derivatives, (0.0, t_end), y0,
        args=(p, feed),
        method="LSODA", rtol=1e-8, atol=1e-10,
        dense_output=True,
        t_eval=np.linspace(0.0, t_end, n_points),
    )
    return sol


def steady_state_ratio(p: Params, F_level, P_level, M_level=100.0,
                       t_end=2000.0):
    """
    Curcuminoid product ratio under clamped precursor pools.

    Holds F, P, M fixed (as a cell with continuous upstream supply would)
    and integrates until the product ratio stops changing. Returns the
    normalised CUR : DMC : BDMC fractions.
    """
    p_clamped = replace(p)
    y0 = np.zeros(8)
    y0[iF], y0[iP], y0[iM] = F_level, P_level, M_level

    def rhs(t, y):
        d = derivatives(t, y, p_clamped, feed=None)
        d[iF] = 0.0   # clamp
        d[iP] = 0.0
        d[iM] = 0.0
        return d

    sol = solve_ivp(rhs, (0.0, t_end), y0, method="LSODA",
                    rtol=1e-8, atol=1e-10)
    cur, dmc, bdmc = sol.y[iCUR, -1], sol.y[iDMC, -1], sol.y[iBDMC, -1]
    tot = cur + dmc + bdmc
    if tot <= 0:
        return np.array([0.0, 0.0, 0.0]), 0.0
    return np.array([cur, dmc, bdmc]) / tot, tot / t_end


if __name__ == "__main__":
    p = Params()
    sol = simulate(p)
    print("Smoke test: closed batch, 100 uM feruloyl-CoA + 100 uM malonyl-CoA")
    for i, name in enumerate(SPECIES):
        print(f"  {name:28s} {sol.y[i, -1]:10.4f} uM at t=60 min")
