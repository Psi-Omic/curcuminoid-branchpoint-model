# Curcuminoid branch-point model

A kinetic model of the two-enzyme branch point that sets curcuminoid composition
in *Curcuma longa*, built entirely from published enzyme kinetics, and used to
ask one question: **can those kinetics produce the curcuminoid profile turmeric
actually has?**

The answer is no, and the gap is large.

## The system

Two type III polyketide synthases act in sequence:

| Enzyme | Reaction |
| --- | --- |
| DCS | starter-CoA + malonyl-CoA → starter-diketide-CoA |
| CURS | starter-CoA + diketide-CoA → curcuminoid |

Both accept feruloyl-CoA (F) and *p*-coumaroyl-CoA (P), so which pair is
combined decides the product:

- F + F-diketide → **curcumin** (CUR)
- F + P-diketide or P + F-diketide → **demethoxycurcumin** (DMC)
- P + P-diketide → **bisdemethoxycurcumin** (BDMC)

Eight species, solved as an ODE system with SciPy. Units are µM, minutes, µM/min.

## Where the parameters come from

Every rate constant is from Katsuyama Y, Kita T, Funa N, Horinouchi S (2009),
*Curcuminoid Biosynthesis by Two Type III Polyketide Synthases in the Herb
Curcuma longa*, J Biol Chem 284(17):11160–11170, doi:10.1074/jbc.M900070200.

One parameter in the system was **not measured** in that paper: DCS acting on
*p*-coumaroyl-CoA, which the authors report as "activity too low to determine".
It is carried as an explicit free parameter (`dcs_P_penalty`) and swept, rather
than assumed. No parameter here was invented to make a result come out.

## Results

**1. The paper is internally inconsistent by a factor of 41.**

The reported co-incubation yield is 1300 nmol/l/h. The kcat and enzyme
concentration reported in the same experiment imply an upper bound 41 times
higher. kcat × [E] is a ceiling on turnover, so the measured yield sits far
beneath what the paper's own constants allow.

Reconciling the two requires about 18% of the purified protein to be
catalytically competent (fitted value 0.1811). That is within the normal range
for recombinant type III PKS preparations, but it is fitted, not measured. It
scales absolute flux only and divides out of every ratio result below.

**2. The published kinetics cannot reproduce turmeric's curcuminoid profile.**

Target composition is converted from the weight percentages quoted in Katsuyama
2009 (≈2%, 0.7%, 0.6%, from Hiserodt et al. 1996) into molar fractions.

| | CUR | DMC | BDMC |
| --- | --- | --- | --- |
| Observed (molar) | 0.575 | 0.219 | 0.206 |
| Best constrained fit | 0.618 | 0.337 | 0.046 |

Bisdemethoxycurcumin comes out **4.5× too low**. Observed DMC:BDMC is 1.06:1;
the model gives 7.34:1. This holds across a 200-fold sweep of the one unmeasured
parameter, so it is a structural result rather than a bad starting guess.

The observed BDMC share becomes reachable only if DCS is given a *preference*
for *p*-coumaroyl-CoA — which Katsuyama et al. explicitly rule out. The fit above
is therefore the best the model can do subject to what the paper actually says.

**3. The proposed role of DCS cooperativity does not hold up.**

DCS on feruloyl-CoA is sigmoidal (Hill n = 1.8, S50 = 46 µM). Testing it across
the substrate range rather than at a single point: cooperativity *helps*
curcumin yield above S50 and *hurts* it below. That is the opposite of a
mechanism for sparing substrate at low concentration. The original comparison
was run at 100 µM, above S50, where cooperativity necessarily looks favourable.

## What this does not say

The model does not show that the enzymes are wrong, or that the measurements
were. The likeliest explanations are that something outside this branch point
shapes the ratio in planta — substrate supply, channelling, additional enzymes,
compartmentation — or that the in-vitro constants do not transfer. The code
documents the assumptions and names the experiments that would separate these.

## Running it

Python 3.11+, NumPy, SciPy, Matplotlib.

```bash
pip install numpy scipy matplotlib
python3 validate.py    # internal consistency check; fits the active fraction
python3 analysis.py    # inversion, allostery, sensitivity
python3 probe.py       # is the observed profile reachable anywhere?
python3 figures.py     # constrained fit + three figures
```

Run them in that order: `validate.py` writes the active fraction the others read.
Outputs land in `results/` and `figures/`. The whole pipeline takes about 15
seconds.

| File | What it does |
| --- | --- |
| `curcuminoid_model.py` | Parameters, rate laws, ODE system |
| `validate.py` | Checks the model against the paper's own co-incubation data; mass balance |
| `analysis.py` | Inverts for the implied F:P ratio; tests allostery; sweeps the unmeasured parameter |
| `probe.py` | 2-D scan asking whether the observed profile is reachable anywhere in parameter space |
| `figures.py` | Constrained fit and the three figures |

## Author

Ani Jaiswal — B.Tech. Biotechnology and Biochemical Engineering, IIT Delhi.
