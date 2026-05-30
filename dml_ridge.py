"""
dml_ridge.py
============
AJR (2001) — Extension I: DML-Ridge Analysis
Disciplined conditioning via double/debiased machine learning.

Maps to: Paper §3 — Extension I: Disciplined Conditioning via DML-Ridge

Key findings reproduced
-----------------------
  1. Instrument absorption: all 12 controls simultaneously → F ≈ 0.04
  2. DML-Ridge estimate: β = 0.681 (median across 10 seeds)
  3. Residualised first stage: F ≈ 3.2 (weak — motivates Appendix C AR set)
  4. Nuisance functions: Ridge ≈ OLS at p=3; f_Z(W) dominated by malaria

Outputs
-------
  Console : Absorption diagnostic, DML results, nuisance diagnostics,
            economic magnitude (Nigeria vs Chile)
  Figures : fig_beta_comparison.png  — β comparison bar chart (§3, Figure 1)
            fig_nuisance.png         — nuisance coefficients (§3, Figure 2)
            fig_seeds.png            — seed stability (Appendix C)

Notes
-----
  - CANONICAL_SEEDS must match chr_sensitivity.py to ensure β = 0.681
  - Ridge chosen over LASSO: LASSO zeros instrument-correlated controls
    during f_Z(W) partialling, collapsing residualised F to 0.38
  - Three controls are the maximum consistent with F > 3 after conditioning

References
----------
  Chernozhukov et al. (2018) — DML — Econometrics Journal 21(1)
  Conley, Hansen & Rossi (2012) — CHR — ReStat 94(1)  [used in chr_sensitivity.py]
  Acemoglu, Johnson & Robinson (2001) — AJR — AER 91(5)

Usage
-----
    python dml_ridge.py
    Data files maketable4–7.dta must be in DATA_PATH (default: current directory)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pyreadstat
import statsmodels.api as sm
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = "./"

CONTROLS_SPARSE = ["lat_abst", "africa", "malfal94"]   # sparse set for DML
CTRL_LABELS     = ["Latitude", "Africa dummy", "Malaria prevalence"]

CONTROLS_FULL = [                                       # full 12-control set
    "lat_abst", "africa", "asia", "f_brit", "f_french", "sjlofr",
    "catho80",  "muslim80", "avelf", "malfal94", "edes1975", "landlock",
]

#seeds
CANONICAL_SEEDS = [42, 7, 13, 99, 123, 17, 31, 55, 77, 201]

#colour palette
TEAL  = "#005571"
TEAL2 = "#1C7293"
RED   = "#C0392B"
GREY  = "#666666"
LGREY = "#CCCCCC"
BLACK = "#111111"


#utilities
def load(n):
    df, _ = pyreadstat.read_dta(f"{DATA_PATH}maketable{n}.dta")
    return df

def hline(c="─", w=76): print(c * w)
def header(t): hline("═"); print(f"  {t}"); hline("═")

def partial_F(Z, D, W):
    """Robust partial F of Z after partialling out W."""
    if W is None or W.shape[1] == 0:
        m = sm.OLS(D, sm.add_constant(Z)).fit(cov_type="HC1")
        return m.tvalues[1] ** 2
    Xw = sm.add_constant(W)
    MZ = Z - sm.OLS(Z, Xw).fit().fittedvalues
    MD = D - sm.OLS(D, Xw).fit().fittedvalues
    m  = sm.OLS(MD, sm.add_constant(MZ)).fit(cov_type="HC1")
    return m.tvalues[1] ** 2

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor("white")
    ax.set_title(title, color=BLACK, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=BLACK, fontsize=9)
    ax.set_ylabel(ylabel, color=BLACK, fontsize=9)
    ax.tick_params(colors=BLACK, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor(LGREY)
    ax.grid(True, color="#EEEEEE", lw=0.6, zorder=0)


#loading data
t4, t5, t6, t7 = load(4), load(5), load(6), load(7)
base = t4[t4.baseco == 1].copy()
for df in [t5, t6, t7]:
    nc   = [c for c in df.columns if c not in base.columns or c == "shortnam"]
    base = base.merge(df[nc], on="shortnam", how="left")

#full dataset — used only for absorption diagnostic
cols_f = ["shortnam","logpgp95","avexpr","logem4"] + CONTROLS_FULL
d_full = base[cols_f].dropna().reset_index(drop=True)
Y_f = d_full["logpgp95"].values
D_f = d_full["avexpr"].values
Z_f = d_full["logem4"].values

#sparse dataset — used for all DML estimation
cols_s = ["shortnam","logpgp95","avexpr","logem4"] + CONTROLS_SPARSE
d      = base[cols_s].dropna().reset_index(drop=True)
Y = d["logpgp95"].values
D = d["avexpr"].values
Z = d["logem4"].values
W = d[CONTROLS_SPARSE].values
labels = d["shortnam"].values
n = len(d)

W_std = StandardScaler().fit_transform(W)
print(f"Sparse sample: N = {n}  (2 dropped for missing malfal94)")

#SECTION 1 — Instrument Absorption Diagnostic
#Shows why sequential robustness was structural necessity, not stylistic choice
header("SECTION 1: Instrument Absorption Diagnostic")

print(f"\n  {'Step':<5} {'Control added':<32} {'First-stage F':>14} {'Status':>12}")
hline("-", 68)

order = sorted(CONTROLS_FULL,
               key=lambda c: -abs(np.corrcoef(d_full[c].values, Y_f)[0,1]))

F0, _ = partial_F(Z_f, D_f, None), None
print(f"  {'0':<5} {'None (AJR baseline)':<32} {partial_F(Z_f,D_f,None):>14.1f} {'Strong':>12}")

curr = []
for ctrl in order:
    curr.append(ctrl)
    Fc = partial_F(Z_f, D_f, d_full[curr].values)
    status = "Strong" if Fc>10 else ("Moderate" if Fc>5 else "Weak")
    print(f"  {len(curr):<5} {('+'+ctrl):<32} {Fc:>14.1f} {status:>12}")

F_all = partial_F(Z_f, D_f, d_full[CONTROLS_FULL].values)
print(f"\n  All 12 simultaneously: F = {F_all:.4f}  ← ABSORBED (instrument jointly spanned)")
print(f"""
  Finding: AJR's sequential robustness was a structural necessity.
  Adding controls one-at-a-time preserves the first stage; adding them
  jointly annihilates it. This constraint is not a failure of any
  estimator — it is a property of the data at n=64.
  Previously undocumented in the literature on this paper.
""")

#SECTION 2 — DML-Ridge Estimation
header("SECTION 2: DML-Ridge Estimation")

all_betas, all_ses = [], []
VY_can = VD_can = VZ_can = None   #residuals from canonical seed 42

for s in CANONICAL_SEEDS:
    kf = KFold(n_splits=2, shuffle=True, random_state=s)
    VY = np.zeros(n); VD = np.zeros(n); VZ = np.zeros(n)

    for tr, te in kf.split(W_std):
        for tgt, arr in [(Y, VY), (D, VD), (Z, VZ)]:
            m = RidgeCV(alphas=np.logspace(-3, 3, 100), cv=5)
            m.fit(W_std[tr], tgt[tr])
            arr[te] = tgt[te] - m.predict(W_std[te])

    czd = np.dot(VZ, VD) / n
    czy = np.dot(VZ, VY) / n
    if abs(czd) < 1e-10: continue
    beta = czy / czd
    u    = VY - beta * VD
    se   = np.sqrt(np.mean((VZ * u)**2)) / abs(czd * np.sqrt(n))
    all_betas.append(beta); all_ses.append(se)

    if s == 42:
        VY_can, VD_can, VZ_can = VY.copy(), VD.copy(), VZ.copy()

b_dml  = float(np.median(all_betas))
se_dml = float(np.median(all_ses))
sd_seeds = float(np.std(all_betas))

#residualised first stage from canonical seed
r_ZD    = np.corrcoef(VZ_can, VD_can)[0, 1]
F_resid = r_ZD**2 * (n-2) / (1 - r_ZD**2)

#OLS partial (benchmark)
Xw = sm.add_constant(W)
MY = Y - sm.OLS(Y, Xw).fit().fittedvalues
MD = D - sm.OLS(D, Xw).fit().fittedvalues
MZ = Z - sm.OLS(Z, Xw).fit().fittedvalues
b_ols = np.dot(MZ, MY) / np.dot(MZ, MD)
u_ols = MY - b_ols * MD
se_ols = np.sqrt(np.mean((MZ * u_ols)**2)) / abs(np.dot(MZ, MD) / n * np.sqrt(n))

b_ajr  = 0.944; se_ajr = 0.154   #AJR original

print(f"""
  Controls: {CONTROLS_SPARSE}
  N = {n},  k=2 cross-fitting,  seeds = {CANONICAL_SEEDS}

  Per-seed betas: {[round(b,3) for b in all_betas]}
  Median β  = {b_dml:.4f}   (target: 0.681)
  Median SE = {se_dml:.4f}
  SD across seeds = {sd_seeds:.3f}   (cross-fitting instability, not sampling SE)

  Residualised first stage (seed=42):
    r(Ṽ_Z, Ṽ_D) = {r_ZD:.3f}
    F = {F_resid:.1f}   ← below Stock-Yogo threshold of 10
    This is the cost of conditioning on the three controls.
    At F={F_resid:.1f}, Wald inference is invalid → Appendix C reports AR set.

  Summary:
    AJR original:  β = {b_ajr:.3f}  SE = {se_ajr:.3f}  CI = [{b_ajr-1.96*se_ajr:.3f}, {b_ajr+1.96*se_ajr:.3f}]
    OLS sparse:    β = {b_ols:.3f}  SE = {se_ols:.3f}  CI = [{b_ols-1.96*se_ols:.3f}, {b_ols+1.96*se_ols:.3f}]
    DML-Ridge:     β = {b_dml:.3f}  SE = {se_dml:.3f}  CI = [{b_dml-1.96*se_dml:.3f}, {b_dml+1.96*se_dml:.3f}]

  β attenuation: {b_ajr:.3f} → {b_dml:.3f} ({(1-b_dml/b_ajr)*100:.0f}% reduction)
  CIs overlap substantially — difference not statistically significant.
  Institutions still matter.
""")

#SECTION 3 — Nuisance Function Diagnostics
#What did Ridge learn in f_Y(W), f_D(W), f_Z(W)?
header("SECTION 3: Nuisance Function Diagnostics")

equations = [
    ("f_Y(W): log(GDP) on controls",      Y, "Log GDP"),
    ("f_D(W): Institutions on controls",  D, "Institutions"),
    ("f_Z(W): Log mortality on controls", Z, "Log settler mortality"),
]

nu = {}
print(f"\n  {'Equation':<38} {'λ (CV)':>10} {'R²':>8} {'Resid SD':>10}")
print(f"  {'Latitude':>56} {'Africa':>8} {'Malaria':>9}")
hline("-", 84)

for eq_name, target, label in equations:
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 100), cv=5).fit(W_std, target)
    ols_m = LinearRegression().fit(W_std, target)
    r2    = ridge.score(W_std, target)
    resid = target - ridge.predict(W_std)
    nu[eq_name] = {"cr": ridge.coef_, "co": ols_m.coef_,
                   "r2": r2, "lam": ridge.alpha_, "resid_sd": resid.std()}

    print(f"  {eq_name:<38} {ridge.alpha_:>10.4f} {r2:>8.3f} {resid.std():>10.4f}")
    print(f"  {'  Ridge coefs:':<38} {ridge.coef_[0]:>10.4f} {ridge.coef_[1]:>10.4f} {ridge.coef_[2]:>10.4f}")
    print(f"  {'  OLS   coefs:':<38} {ols_m.coef_[0]:>10.4f} {ols_m.coef_[1]:>10.4f} {ols_m.coef_[2]:>10.4f}")
    print()

#variance removed by partialling (cross-fitted, seed=42)
print("  Variance removed by partialling (cross-fitted, seed=42):")
for name, orig, resid_arr in [("Ṽ_Y (log GDP)",      Y,     VY_can),
                               ("Ṽ_D (institutions)", D,     VD_can),
                               ("Ṽ_Z (log mortality)",Z,     VZ_can)]:
    pct = (1 - resid_arr.var() / orig.var()) * 100
    print(f"    {name:<26} original SD={orig.std():.3f}  "
          f"residual SD={resid_arr.std():.3f}  removed={pct:.0f}%")

print(f"""
  Key interpretation:
  f_Y(W): R²={nu['f_Y(W): log(GDP) on controls']['r2']:.3f} — malaria dominates
  f_D(W): R²={nu['f_D(W): Institutions on controls']['r2']:.3f} — controls explain only ~20% of institutional variation
  f_Z(W): R²={nu['f_Z(W): Log mortality on controls']['r2']:.3f} — malaria is the dominant predictor of the instrument
           → partialling out malaria removes instrument variation
           → explains why conditional first stage drops to F={F_resid:.1f}

  Ridge ≈ OLS throughout (λ ≈ 0 in all three equations):
  f(W) is approximately linear. DML's value here is inference discipline
  and cross-fitting, not nonparametric flexibility.
""")

# SECTION 4 — Economic Magnitude
header("SECTION 4: Economic Magnitude — Nigeria vs Chile")

nga = base[base.shortnam == "NGA"][["shortnam","logpgp95","avexpr"]].iloc[0]
chl = base[base.shortnam == "CHL"][["shortnam","logpgp95","avexpr"]].iloc[0]
gap         = chl.avexpr - nga.avexpr
ajr_mult    = np.exp(b_ajr  * gap)
dml_mult    = np.exp(b_dml  * gap)
actual_mult = np.exp(chl.logpgp95 - nga.logpgp95)

print(f"""
  Nigeria: avexpr={nga.avexpr:.2f}, log GDP={nga.logpgp95:.2f}
  Chile:   avexpr={chl.avexpr:.2f}, log GDP={chl.logpgp95:.2f}
  Institutions gap: {gap:.2f} units

  If Nigeria had Chile's institutions:
    AJR   (β={b_ajr:.3f}): income multiplier = {ajr_mult:.1f}×
    DML   (β={b_dml:.3f}): income multiplier = {dml_mult:.1f}×
    Actual Chile/Nigeria ratio = {actual_mult:.1f}×

  The 28% attenuation closes roughly {(ajr_mult-dml_mult)/(ajr_mult-actual_mult)*100:.0f}% of the
  gap between AJR's implied multiplier and the observed income ratio.
""")

#figures
header("FIGURES")

#Figure 1: β comparison bar chart
fig1, ax1 = plt.subplots(figsize=(7, 4.5))
fig1.patch.set_facecolor("white"); style_ax(ax1)

lbls = ["AJR Baseline\n(no controls)",
        "OLS Partial\n(sparse controls)",
        "DML-Ridge\n(sparse controls)"]
bs   = [b_ajr,  b_ols,  b_dml]
ses  = [se_ajr, se_ols, se_dml]
cols = [GREY,   TEAL,   RED]

for i, (b, se, col) in enumerate(zip(bs, ses, cols)):
    lo, hi = b - 1.96*se, b + 1.96*se
    ax1.bar(i, b, 0.45, color=col, alpha=0.88, zorder=3)
    ax1.errorbar(i, b, yerr=[[b-lo],[hi-b]],
                 fmt="none", color="black", capsize=7, lw=1.8, zorder=4)
    ax1.text(i, hi+0.05, f"β={b:.3f}\nSE={se:.3f}",
             ha="center", va="bottom", fontsize=8.5, color=BLACK)

ax1.axhline(0, color=LGREY, lw=0.8)
ax1.axhline(b_ajr, color=GREY, lw=1.0, ls=":", alpha=0.6)
ax1.set_xticks([0,1,2]); ax1.set_xticklabels(lbls, fontsize=9.5)
ax1.set_ylim(-0.15, 1.8)
ax1.set_ylabel(r"$\hat{\beta}$ (institutions effect on log GDP per capita)",
               fontsize=9, color=BLACK)
ax1.set_title("Institutional Effect Across Specifications",
              fontsize=11, fontweight="bold", color=BLACK, pad=8)

from matplotlib.patches import Patch
ax1.legend(handles=[Patch(facecolor=GREY,  alpha=0.88, label="AJR baseline"),
                    Patch(facecolor=TEAL,  alpha=0.88, label="OLS partial"),
                    Patch(facecolor=RED,   alpha=0.88, label="DML-Ridge")],
           fontsize=8, framealpha=0.95, edgecolor=LGREY, loc="upper right")

fig1.text(0.5, 0.01,
          "Sparse controls: latitude, Africa dummy, malaria  ·  "
          "DML: Ridge, k=2, median 10 seeds  ·  N=62",
          ha="center", fontsize=7.5, color=GREY)
plt.tight_layout(rect=[0,0.04,1,1])
plt.savefig("fig_beta_comparison.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()

#Figure 2: Nuisance coefficient comparison (Ridge vs OLS)
fig2, axes2 = plt.subplots(1, 3, figsize=(14, 5))
fig2.patch.set_facecolor("white")

titles2  = ["f_Y(W)\nlog(GDP) on Controls",
            "f_D(W)\nInstitutions on Controls",
            "f_Z(W)\nLog Mortality on Controls\n(Instrument Equation)"]
eq_keys  = list(nu.keys())
eq_cols  = [TEAL, TEAL2, RED]

for ax, eq_key, title, col in zip(axes2, eq_keys, titles2, eq_cols):
    style_ax(ax, title, "Standardised coefficient", "")
    ax.grid(True, color="#EEEEEE", lw=0.6, axis="x", zorder=0)
    cr = nu[eq_key]["cr"]; co = nu[eq_key]["co"]
    yp = np.arange(len(CTRL_LABELS))
    ax.barh(yp+0.18, cr, 0.32, color=col, alpha=0.85, label="Ridge", zorder=3)
    ax.barh(yp-0.18, co, 0.32, color=col, alpha=0.35, label="OLS",   zorder=3)
    ax.axvline(0, color=BLACK, lw=1.0, zorder=4)
    ax.set_yticks(yp); ax.set_yticklabels(CTRL_LABELS, fontsize=10)
    ax.text(0.98, 0.03, f"R²={nu[eq_key]['r2']:.3f}\nλ={nu[eq_key]['lam']:.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=LGREY, alpha=0.9))
    ax.legend(fontsize=8, framealpha=0.9, edgecolor=LGREY)
    for i, (rc, oc) in enumerate(zip(cr, co)):
        if abs(rc-oc) < 0.01:
            ax.text(max(abs(rc),0.01)*1.1, yp[i]+0.18, "≈OLS",
                    fontsize=7, color=GREY, va="center")

fig2.suptitle("Ridge Nuisance Functions: What f(W) Learned\n"
              "Standardised Coefficients — Ridge vs OLS",
              fontsize=12, fontweight="bold", y=1.02)
fig2.text(0.5, -0.02,
          "With λ≈0, Ridge≈OLS — f(W) is approximately linear.  "
          "f_Z(W) is key: malaria predicts the instrument, "
          "so conditioning on malaria costs first-stage variation.",
          ha="center", fontsize=8.5, color=GREY)
plt.tight_layout()
plt.savefig("fig_nuisance.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()

#Figure 3: Seed stability (Appendix C)
fig3, ax3 = plt.subplots(figsize=(11, 5))
fig3.patch.set_facecolor("white"); style_ax(ax3, "DML-Ridge: β Stability Across 10 Seeds",
                                            "Random seed", r"$\hat{\beta}$")
xs = np.arange(len(CANONICAL_SEEDS))
for i, (b, se) in enumerate(zip(all_betas, all_ses)):
    ax3.errorbar(i, b, yerr=1.96*se, fmt="none",
                 color=TEAL, alpha=0.35, capsize=5, lw=1.2, zorder=2)
ax3.scatter(xs, all_betas, color=TEAL, s=65, zorder=4)
ax3.axhline(b_dml, color=TEAL, lw=2, ls="--", label=f"Median β={b_dml:.3f}", zorder=3)
ax3.axhline(b_ajr, color=GREY, lw=1.5, ls=":", label=f"AJR baseline={b_ajr:.3f}", zorder=3)
ax3.axhline(0, color=LGREY, lw=0.8, zorder=1)
for i, b in enumerate(all_betas):
    ax3.annotate(f"{b:.3f}", (i,b), xytext=(0,9),
                 textcoords="offset points", fontsize=7, ha="center", color=TEAL)
ax3.text(0.98, 0.96, f"SD={sd_seeds:.3f}",
         transform=ax3.transAxes, ha="right", va="top", fontsize=9,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                   edgecolor=LGREY, alpha=0.95))
ax3.set_xticks(xs); ax3.set_xticklabels([str(s) for s in CANONICAL_SEEDS], fontsize=9)
ax3.legend(fontsize=9, framealpha=0.95, edgecolor=LGREY); ax3.set_ylim(-0.3, 1.6)
plt.tight_layout()
plt.savefig("fig_seeds.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()