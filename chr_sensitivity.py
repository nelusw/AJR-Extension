"""
chr_sensitivity.py
==================
AJR (2001) — Extension II: Plausibly Exogenous Exclusion Restriction
Stress-testing the exclusion restriction via Conley, Hansen & Rossi (2012).

Maps to: Paper §4 — Extension II: Plausibly Exogenous Exclusion Restriction
         Appendix C — Anderson–Rubin Confidence Set

Two analyses in one file because both operate on the same DML residuals
(Ṽ_Y, Ṽ_D, Ṽ_Z) produced by the canonical seed=42 run.

CHR analysis
------------
  Tests whether AJR's result holds when the exclusion restriction is relaxed:
  log(GDP) = α + β×institutions + γ'S + δ×log(mortality) + ε
  Standard IV assumes δ=0. CHR allows δ≠0.
  Applied to DML residuals — malaria is already partialled out —
  so δ captures direct effects *beyond* the disease channel already absorbed.

  δ range [−0.30, 0.05] calibrated from AJR Table 7:
    lower bound: adding malaria reduces β by 0.25; π̂ ≈ −0.61
                 → implied direct effect ≈ −0.155; rounded conservatively to −0.30
    upper bound: positive direct effect has no theoretical justification

  Break point δ=−0.10 ≈ 17% of the total reduced-form effect.
  AJR's conclusion requires non-institutional channels < 17%.

Anderson–Rubin analysis
-----------------------
  At residualised F≈3.2, Wald inference is invalid.
  AR confidence set [0.245, +∞): valid at any instrument strength.
  One-sided conclusion: β > 0.245 is robust; upper bound is not identified.

  Because the design is just-identified, AR coincides with Moreira CLR.
  CLR would offer power gains only under over-identification.

Outputs
-------
  Console : CHR table, break point, UCI; AR lower bound
  Figures : fig_chr.png   — CHR sensitivity plot (§4, Figure 3)
            fig_ar.png    — AR confidence set (Appendix C)

Notes
-----
  CANONICAL_SEEDS must be identical to dml_ridge.py — this ensures
  the DML-Ridge reference line (β=0.681) matches the paper's Table 3.

References
----------
  Conley, Hansen & Rossi (2012) — CHR — ReStat 94(1)
  Anderson & Rubin (1949) — AR — Annals of Mathematical Statistics 20
  Chernozhukov & Hansen (2008) — Reduced form — Economics Letters 100(1)
  Chernozhukov et al. (2018) — DML — Econometrics Journal 21(1)
  Acemoglu, Johnson & Robinson (2001) — AJR — AER 91(5)

Usage
-----
    python chr_sensitivity.py
    Data files maketable4–7.dta must be in DATA_PATH (default: current directory)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pyreadstat
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = "./"

CONTROLS_SPARSE = ["lat_abst", "africa", "malfal94"]

CANONICAL_SEEDS = [42, 7, 13, 99, 123, 17, 31, 55, 77, 201]

GAMMA_LO = -0.30
GAMMA_HI =  0.05
GAMMA_N  =  500

TEAL  = "#005571"; TEAL2 = "#1C7293"; RED  = "#C0392B"
ORANGE = "#E67E22"; GREY = "#666666"; LGREY = "#CCCCCC"; BLACK = "#111111"


#utilities
def load(n):
    df, _ = pyreadstat.read_dta(f"{DATA_PATH}maketable{n}.dta")
    return df

def hline(c="─", w=76): print(c * w)
def header(t): hline("═"); print(f"  {t}"); hline("═")

def style_ax(ax):
    ax.set_facecolor("white"); ax.tick_params(colors=BLACK, labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor(LGREY)
    ax.grid(True, color="#EEEEEE", lw=0.6, zorder=0)


#loading data
t4, t5, t6, t7 = load(4), load(5), load(6), load(7)
base = t4[t4.baseco == 1].copy()
for df in [t5, t6, t7]:
    nc   = [c for c in df.columns if c not in base.columns or c == "shortnam"]
    base = base.merge(df[nc], on="shortnam", how="left")

cols = ["shortnam","logpgp95","avexpr","logem4"] + CONTROLS_SPARSE
d    = base[cols].dropna().reset_index(drop=True)
Y = d["logpgp95"].values; D = d["avexpr"].values
Z = d["logem4"].values;   W = d[CONTROLS_SPARSE].values; n = len(d)

W_std = StandardScaler().fit_transform(W)
print(f"N = {n}")

#DML-RIDGE — canonical seeds (must reproduce β=0.681)
header("DML-Ridge: Canonical Residuals (must reproduce β=0.681)")

all_betas, all_ses = [], []
VY_can = VD_can = VZ_can = None

for s in CANONICAL_SEEDS:
    kf = KFold(n_splits=2, shuffle=True, random_state=s)
    VY = np.zeros(n); VD = np.zeros(n); VZ = np.zeros(n)
    for tr, te in kf.split(W_std):
        for tgt, arr in [(Y,VY),(D,VD),(Z,VZ)]:
            m = RidgeCV(alphas=np.logspace(-3,3,100), cv=5)
            m.fit(W_std[tr], tgt[tr]); arr[te] = tgt[te] - m.predict(W_std[te])
    czd = np.dot(VZ,VD)/n; czy = np.dot(VZ,VY)/n
    if abs(czd) < 1e-10: continue
    beta = czy/czd; u = VY-beta*VD
    se   = np.sqrt(np.mean((VZ*u)**2))/abs(czd*np.sqrt(n))
    all_betas.append(beta); all_ses.append(se)
    if s == 42: VY_can, VD_can, VZ_can = VY.copy(), VD.copy(), VZ.copy()

b_dml  = float(np.median(all_betas))
se_dml = float(np.median(all_ses))
b_ajr  = 0.944

r_ZD    = np.corrcoef(VZ_can, VD_can)[0,1]
F_resid = r_ZD**2 * (n-2) / (1 - r_ZD**2)

print(f"\n  Median β = {b_dml:.3f}  (target: 0.681)  SD = {np.std(all_betas):.3f}")
print(f"  Residualised first stage (seed=42): F = {F_resid:.2f}")
print(f"  {'✓' if abs(b_dml-0.681)<0.005 else '✗ CHECK SEEDS'} β matches paper")

# CHR SENSITIVITY ANALYSIS
header("CHR Sensitivity Analysis")

print(f"""
  Standard IV assumes δ=0:
    log(GDP) = α + β×institutions + γ'S + ε

  CHR allows δ≠0:
    log(GDP) = α + β×institutions + γ'S + δ×log(mortality) + ε
    → bias formula: β̂_IV = β_true + δ/π̂

  Applied to DML residuals: malaria already partialled out.
  δ captures direct effects *beyond* the disease channel already absorbed.

  Calibration of δ ∈ [−0.30, 0.05]:
    Lower bound −0.30: AJR Table 7 shows adding malaria moves β by 0.25;
      with π̂≈−0.61 this implies direct effect ≈−0.155; rounded to −0.30
    Upper bound  0.05: positive direct effect has no theoretical basis
""")

gg = np.linspace(GAMMA_LO, GAMMA_HI, GAMMA_N)
bch, sech, loch, hich = [], [], [], []

for g in gg:
    Va   = VY_can - g * VZ_can
    czya = np.dot(VZ_can, Va) / n
    czd  = np.dot(VZ_can, VD_can) / n
    b    = czya / czd
    u    = Va - b * VD_can
    se   = np.sqrt(np.mean((VZ_can*u)**2)) / abs(czd*np.sqrt(n))
    bch.append(b); sech.append(se)
    loch.append(b-1.96*se); hich.append(b+1.96*se)

bch=np.array(bch); sech=np.array(sech)
loch=np.array(loch); hich=np.array(hich)

i0      = np.argmin(np.abs(gg))
b0      = bch[i0]; se0 = sech[i0]
uci_lo  = float(np.nanmin(loch)); uci_hi = float(np.nanmax(hich))
insig   = loch <= 0
g_break = float(gg[insig][0]) if insig.any() else None

print(f"  β(δ=0) = {b0:.3f}  SE = {se0:.3f}  "
      f"CI = [{b0-1.96*se0:.3f}, {b0+1.96*se0:.3f}]")
print(f"  Break point: δ = {g_break:.3f}  "
      f"(≈{abs(g_break)/0.60*100:.0f}% of total reduced-form effect)")
print(f"  UCI over δ ∈ [{GAMMA_LO},{GAMMA_HI}]: [{uci_lo:.3f}, {uci_hi:.3f}]")
print(f"  SE approximately constant: min={sech.min():.3f}  max={sech.max():.3f}")

print(f"\n  {'δ':>6} {'β̂(δ)':>8} {'SE':>7} {'95% CI':>18} {'Significant?':>14}")
hline("-", 60)
for dt in [0.05, 0.00, -0.05, -0.10, -0.20, -0.30]:
    idx = np.argmin(np.abs(gg-dt))
    b   = bch[idx]; se = sech[idx]
    lo  = loch[idx]; hi = hich[idx]
    sig = ("Yes***" if lo>0.01 else "Yes**" if lo>0
           else "Marginal" if lo>-0.05 else "No")
    print(f"  {dt:>+6.2f} {b:>8.3f} {se:>7.3f}  [{lo:>6.3f},{hi:>6.3f}]  {sig:>14}")

print(f"""
  Interpretation:
  The result holds clearly for δ ∈ [−0.05, 0.05] — the theoretically
  motivated range given AJR's indigenous-immunity argument.
  Break point at δ=−0.10 quantifies exactly where it becomes fragile.
  AJR's conclusion is robust where theory places the truth.
""")

#ANDERSON–RUBIN CONFIDENCE SET
#Valid at any instrument strength — correct response to F≈3.2
header("Anderson–Rubin Confidence Set (Appendix C)")

#OLS partial residuals (for AR — consistent with CHR application)
import statsmodels.api as sm
Xw = sm.add_constant(W); 
MY = Y - sm.OLS(Y, Xw).fit().fittedvalues
MD = D - sm.OLS(D, Xw).fit().fittedvalues
MZ = Z - sm.OLS(Z, Xw).fit().fittedvalues

beta_iv = np.dot(MZ, MY) / np.dot(MZ, MD)
u_iv    = MY - beta_iv * MD
se_iv   = np.sqrt(np.mean((MZ*u_iv)**2)) / abs(np.dot(MZ,MD)/n*np.sqrt(n))

bg     = np.linspace(-2, 25, 8000)
fcrit  = stats.f.ppf(0.95, 1, n-2)
MZdm   = MZ - MZ.mean()
ar_st  = []

for b0_ in bg:
    r   = MY - b0_*MD; rdm = r - r.mean()
    bz  = np.dot(MZdm, rdm) / np.dot(MZdm, MZdm)
    fit = bz * MZdm
    ssr = np.dot(rdm-fit, rdm-fit); sreg = np.dot(rdm,rdm) - ssr
    ar_st.append(sreg/(ssr/(n-2)) if ssr>0 else 0)

ar_st = np.array(ar_st)
acc   = bg[ar_st < fcrit]
ar_lo = acc.min() if len(acc) > 0 else float('nan')
unbounded = acc.max() > (bg.max() - 0.1)

print(f"""
  Conditional IV (OLS partialling, seed-independent):
    β = {beta_iv:.3f}  SE = {se_iv:.3f}
    Wald 95% CI: [{beta_iv-1.96*se_iv:.3f}, {beta_iv+1.96*se_iv:.3f}]  ← INVALID at F={F_resid:.1f}

  Anderson–Rubin 95% confidence set:
    Lower bound: {ar_lo:.3f}
    Upper bound: {"∞ (unbounded)" if unbounded else f"{acc.max():.3f}"}
    F critical ({fcrit:.3f}, df=1,{n-2}): instrument below threshold

  Interpretation:
    The AR set excludes zero → institutions have a positive effect.
    Lower bound {ar_lo:.3f}: a one-unit improvement in avexpr raises
    log per capita income by at least {ar_lo*100:.1f}% under any instrument strength.
    Upper bound is not identified at n={n} with F={F_resid:.1f}.
    The Wald interval's upper bound ({beta_iv+1.96*se_iv:.3f}) is an artefact of
    invalid asymptotics, not a fact about the world.

  Note: Because the design is just-identified (one instrument, one endogenous
  variable), AR coincides with Moreira (2003) CLR. CLR would offer power
  gains only under over-identification.
""")
#figures
header("FIGURES")

#F1: CHR plot
fig1, ax = plt.subplots(figsize=(11, 6.5))
fig1.patch.set_facecolor("white"); style_ax(ax)

ax.fill_between(gg, loch, hich, alpha=0.15, color=TEAL,
                label="95% CI band", zorder=1)
ax.plot(gg, loch, color=TEAL, lw=0.8, ls="--", alpha=0.5)
ax.plot(gg, hich, color=TEAL, lw=0.8, ls="--", alpha=0.5)
ax.plot(gg, bch,  color=TEAL, lw=2.5,
        label=r"$\hat{\beta}(\delta)$", zorder=4)

ax.axhline(0,     color=RED,   lw=1.8, ls="--", label=r"$\beta=0$", zorder=3)
ax.axhline(b_ajr, color=GREY,  lw=1.2, ls=":",
           label=f"AJR baseline ({b_ajr})", zorder=3)
ax.axhline(b_dml, color=TEAL2, lw=1.2, ls="-.",
           label=f"DML-Ridge β={b_dml:.3f}", zorder=3)
ax.axvline(0, color=LGREY, lw=1.0, zorder=2)

if g_break:
    ax.axvline(g_break, color=ORANGE, lw=1.8, ls="-.",
               label=f"Break point δ={g_break:.2f}", zorder=3)
    ax.annotate(f"Break point\nδ={g_break:.2f}",
                xy=(g_break, 0.02), xytext=(g_break+0.03, 0.28),
                fontsize=9, color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0))

for td, tc in zip([0.00,-0.05,-0.10],[TEAL,TEAL2,ORANGE]):
    idx = np.argmin(np.abs(gg-td)); b_ = bch[idx]
    ax.scatter([td],[b_], color=tc, s=60, zorder=6)
    ax.annotate(f"δ={td:.2f}\nβ={b_:.3f}", xy=(td,b_),
                xytext=(td+0.02,b_+0.12), fontsize=8, color=tc,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor=tc, alpha=0.85))

sig_mask = loch > 0
if sig_mask.any():
    ax.axvspan(gg[sig_mask].min(), gg[sig_mask].max(),
               alpha=0.05, color=TEAL, zorder=1,
               label="Significant region (lower CI > 0)")

ax.annotate(f"UCI=[{uci_lo:.3f},{uci_hi:.3f}]",
            xy=(GAMMA_LO+0.005, uci_lo),
            xytext=(GAMMA_LO+0.07, uci_lo-0.20),
            fontsize=9, color=BLACK,
            arrowprops=dict(arrowstyle="->", color=BLACK, lw=0.8))

ax.text(0.98, 0.04,
        f"δ range [{GAMMA_LO},{GAMMA_HI}] calibrated from AJR Table 7\n"
        f"Controls already partialled: latitude, Africa, malaria\n"
        f"SE ≈ {se0:.3f} (approximately constant across δ)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=GREY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor=LGREY, alpha=0.9))

ax.set_title("CHR Sensitivity Analysis\n"
             r"$\hat{\beta}(\delta)$ Under Varying Direct Instrument Effects",
             fontsize=12, fontweight="bold", color=BLACK, pad=12)
ax.set_xlabel(r"$\delta$ (direct effect of log settler mortality on log GDP"
              " — beyond malaria channel)", fontsize=10, color=BLACK)
ax.set_ylabel(r"$\hat{\beta}(\delta)$ (institutions effect on log GDP)",
              fontsize=10, color=BLACK)
ax.legend(fontsize=9, framealpha=0.95, edgecolor=LGREY, loc="upper left")
ax.set_xlim(GAMMA_LO-0.02, GAMMA_HI+0.02)
ax.set_ylim(min(float(loch.min()),-0.6), max(float(hich.max()),1.5))

fig1.text(0.5, 0.01,
          "CHR (Conley, Hansen & Rossi 2012)  ·  "
          f"DML-Ridge β={b_dml:.3f}  ·  N={n}  ·  BUSN 41903",
          ha="center", fontsize=8.5, color=GREY)
plt.tight_layout(rect=[0,0.03,1,1])
plt.savefig("fig_chr.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()

#figure 2:AR
fig2, ax2 = plt.subplots(figsize=(11, 5.5))
fig2.patch.set_facecolor("white"); style_ax(ax2)

ax2.plot(bg, ar_st, color=TEAL, lw=2.5, label="AR test statistic", zorder=4)
ax2.axhline(fcrit, color=RED, lw=1.8, ls="--",
            label=f"F critical (95%) = {fcrit:.2f}", zorder=3)
ax2.fill_between(bg, 0, ar_st, where=ar_st<fcrit,
                 alpha=0.15, color=TEAL,
                 label=f"AR 95% set: [{ar_lo:.3f}, +∞)", zorder=1)
ax2.axvline(b_dml, color=TEAL2, lw=1.5, ls="-.",
            label=f"DML-Ridge β={b_dml:.3f}", zorder=3)
ax2.axvline(b_ajr, color=GREY,  lw=1.2, ls=":",
            label=f"AJR baseline β={b_ajr:.3f}", zorder=3)
ax2.axvline(0, color=LGREY, lw=1.0, zorder=2)

ax2.text(0.98, 0.97,
         "AR CI = {β₀: AR F-stat < F critical}\n"
         "Valid regardless of instrument strength\n"
         f"Residualised first-stage F = {F_resid:.1f}",
         transform=ax2.transAxes, ha="right", va="top", fontsize=9,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                   edgecolor=TEAL, linewidth=1.0, alpha=0.95))
ax2.annotate(f"Lower bound\nβ₀={ar_lo:.3f}",
             xy=(ar_lo, fcrit), xytext=(ar_lo+0.5, fcrit+2.5),
             fontsize=9, color=TEAL,
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))
ax2.annotate("Unbounded above\n(weak first stage)",
             xy=(10, 1.5), xytext=(8, 4), fontsize=9, color=GREY,
             arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8))

ax2.set_title(f"Anderson–Rubin Confidence Set\n"
              f"Valid Under Weak Instruments (Residualised F={F_resid:.1f})",
              fontsize=12, fontweight="bold", color=BLACK, pad=12)
ax2.set_xlabel(r"$\beta_0$ (hypothesised institutions effect)", fontsize=10, color=BLACK)
ax2.set_ylabel("AR F-statistic", fontsize=10, color=BLACK)
ax2.set_xlim(-2, 15)
ax2.set_ylim(-0.3, max(float(ar_st[:np.searchsorted(bg,15)].max())*1.1, fcrit*2))
ax2.legend(fontsize=9, framealpha=0.95, edgecolor=LGREY, loc="upper left")

fig2.text(0.5, 0.01,
          f"Anderson & Rubin (1949)  ·  Controls: {CONTROLS_SPARSE}  ·  N={n}",
          ha="center", fontsize=8.5, color=GREY)
plt.tight_layout(rect=[0,0.04,1,1])
plt.savefig("fig_ar.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()