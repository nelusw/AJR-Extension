"""
appendix_diagnostics.py
=======================
AJR (2001) — Appendix Diagnostics
Produces all appendix-level figures and supporting output.

Maps to:
  Appendix A — Methodological journey (all approaches attempted)
  Appendix B — Nuisance function visualisation
  Appendix C — Instrument absorption chart + Africa/non-Africa split
  Appendix D — Nine-panel bivariate scatter (→ produced by replication.py)

These diagnostics are NOT required to reproduce the main results.
Main results: dml_ridge.py (Extension I) and chr_sensitivity.py (Extension II).

Methodological journey summary
-------------------------------
  Approach          β̂        SE      First-stage F  Status
  ─────────────────────────────────────────────────────────
  AJR baseline      0.944    0.154   16.8           ✓ Benchmark
  PDS-LASSO A       4.68     9.66    <1             ✗ SE>5; controls into IV step
  PDS-LASSO B       3.41     5.59    <1             ✗ SE>5; same root cause
  PDS-LASSO C      −5.54    29.9     ≈0             ✗ SE>5; instrument absorbed
  DML-LASSO         0.74    17.5     0.38           ✗ LASSO zeroed Z-correlated controls
  DML-RF            1.20     0.82    n/a            ~ SD=1.6 across seeds; unstable
  DML-Ridge         0.681    0.221   ≈3.2           ✓ Preferred

Outputs
-------
  Console : Methodological journey, variance table, Africa split
  Figures : fig_nuisance_fitted.png  — fitted vs actual for f_Y, f_D, f_Z
            fig_absorption.png       — first-stage F absorption chart

Usage
-----
    python appendix_diagnostics.py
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

CONTROLS_SPARSE = ["lat_abst", "africa", "malfal94"]
CTRL_LABELS     = ["Latitude", "Africa dummy", "Malaria prevalence"]

CONTROLS_FULL = [
    "lat_abst", "africa", "asia", "f_brit", "f_french", "sjlofr",
    "catho80",  "muslim80", "avelf", "malfal94", "edes1975", "landlock",
]

CANONICAL_SEEDS = [42, 7, 13, 99, 123, 17, 31, 55, 77, 201]

TEAL  = "#005571"; TEAL2 = "#1C7293"; RED    = "#C0392B"
ORANGE= "#E67E22"; GREY  = "#666666"; LGREY  = "#CCCCCC"; BLACK = "#111111"


#utilities
def load(n):
    df, _ = pyreadstat.read_dta(f"{DATA_PATH}maketable{n}.dta")
    return df

def hline(c="─", w=76): print(c * w)
def header(t): hline("═"); print(f"  {t}"); hline("═")

def partial_F(Z, D, W):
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

cols_f = ["shortnam","logpgp95","avexpr","logem4"] + CONTROLS_FULL
d_full = base[cols_f].dropna().reset_index(drop=True)
Y_f = d_full["logpgp95"].values
D_f = d_full["avexpr"].values
Z_f = d_full["logem4"].values

cols_s = ["shortnam","logpgp95","avexpr","logem4"] + CONTROLS_SPARSE
d      = base[cols_s].dropna().reset_index(drop=True)
Y = d["logpgp95"].values; D = d["avexpr"].values
Z = d["logem4"].values;   W = d[CONTROLS_SPARSE].values
labels = d["shortnam"].values; n = len(d)
W_std  = StandardScaler().fit_transform(W)


#Appendix A
header("APPENDIX A: Methodological Journey")

print(f"""
  ┌─────────────────────┬───────────┬────────────┬─────────────┬──────────────────────────────────┐
  │ Approach            │    β̂      │     SE     │ First-stg F │ Status / Root cause              │
  ├─────────────────────┼───────────┼────────────┼─────────────┼──────────────────────────────────┤
  │ AJR baseline        │   0.944   │    0.154   │    16.8     │ ✓ Benchmark                      │
  ├─────────────────────┼───────────┼────────────┼─────────────┼──────────────────────────────────┤
  │ PDS-LASSO A         │   4.68    │    9.66    │    < 1      │ ✗ Controls entered IV step       │
  │ PDS-LASSO B (1-SE)  │   3.41    │    5.59    │    < 1      │ ✗ Same root cause                │
  │ PDS-LASSO C (12 ctrl│  −5.54    │   29.9     │    ≈ 0      │ ✗ Instrument absorbed in IV      │
  ├─────────────────────┼───────────┼────────────┼─────────────┼──────────────────────────────────┤
  │ DML-LASSO           │   0.74    │   17.5     │    0.38     │ ✗ LASSO zeroed Z-correlated W    │
  ├─────────────────────┼───────────┼────────────┼─────────────┼──────────────────────────────────┤
  │ DML-RF              │   1.20    │    0.82    │    n/a      │ ~ SD=1.6 across seeds; n=62 too  │
  │                     │           │            │             │   small for nonparametric fitting │
  ├─────────────────────┼───────────┼────────────┼─────────────┼──────────────────────────────────┤
  │ DML-Ridge (sparse)  │   0.681   │    0.221   │    ≈ 3.2    │ ✓ Preferred specification        │
  └─────────────────────┴───────────┴────────────┴─────────────┴──────────────────────────────────┘

  Why LASSO failed:
    LASSO zeros out controls that correlate with the instrument (malaria)
    during the f_Z(W) partialling step. Because malaria predicts settler
    mortality (r=0.72), LASSO discards exactly the variation that identifies
    the first stage, collapsing residualised F to 0.38.
    Ridge shrinks smoothly without zeroing — preserves first-stage variation.

  Why Random Forest failed:
    k=2 folds leave ~31 observations per training fold.
    RF's nonparametric flexibility that works at large n becomes a liability:
    high-variance nuisance estimates propagate into β̂.
    SD=1.6 across seeds vs SD=0.13 for Ridge.

  Why three controls and not more:
    The absorption diagnostic (dml_ridge.py Section 1) shows each additional
    control beyond the sparse set further reduces the residualised first stage.
    A fourth control pushes F below 3, rendering even AR inference uninformative.
""")


#Appendix B
header("APPENDIX B: Nuisance Function Diagnostics")

equations = [
    ("f_Y(W)", Y, "log(GDP)",       "Log GDP per capita (1995)"),
    ("f_D(W)", D, "institutions",   "Avg Protection vs Expropriation"),
    ("f_Z(W)", Z, "log(mortality)", "Log Settler Mortality"),
]

models = {}
for nm, tgt, short, full in equations:
    r  = RidgeCV(alphas=np.logspace(-3,3,100), cv=5).fit(W_std, tgt)
    models[nm] = {"fitted": r.predict(W_std),
                  "resid":  tgt - r.predict(W_std),
                  "r2":     r.score(W_std, tgt),
                  "model":  r}

# Variance removed (cross-fitted, seed=42)
kf = KFold(n_splits=2, shuffle=True, random_state=42)
VY = np.zeros(n); VD = np.zeros(n); VZ = np.zeros(n)
for tr, te in kf.split(W_std):
    for tgt, arr in [(Y,VY),(D,VD),(Z,VZ)]:
        m = RidgeCV(alphas=np.logspace(-3,3,100), cv=5)
        m.fit(W_std[tr], tgt[tr]); arr[te] = tgt[te] - m.predict(W_std[te])

print("\n  Variance removed by partialling (cross-fitted, seed=42):")
print(f"  {'Series':<26} {'Original SD':>12} {'Residual SD':>12} {'% Removed':>10}")
hline("-", 65)
for name, orig, resid_arr in [("Ṽ_Y (log GDP)",       Y, VY),
                               ("Ṽ_D (institutions)",  D, VD),
                               ("Ṽ_Z (log mortality)", Z, VZ)]:
    pct = (1 - resid_arr.var() / orig.var()) * 100
    print(f"  {name:<26} {orig.std():>12.3f} {resid_arr.std():>12.3f} {pct:>10.0f}%")

print(f"""
  Key: Ṽ_Z loses 56% of its variance to partialling.
  This directly accounts for the first-stage drop from F=15.5 to F=3.2.
  The instrument and malaria are strongly collinear (r=0.72), so conditioning
  on malaria removes more than half the instrument's identifying variation.
""")

#Figure: Fitted vs actual
fig_b1, axes_b1 = plt.subplots(1, 3, figsize=(16, 5.5))
fig_b1.patch.set_facecolor("white")
eq_cols = [TEAL, TEAL2, RED]

for ax, (nm, tgt, short, full), col in zip(axes_b1, equations, eq_cols):
    style_ax(ax, f"{nm}\n{full}", "f(W) fitted values", f"Actual {short}")
    fitted = models[nm]["fitted"]; resid = models[nm]["resid"]
    r2     = models[nm]["r2"]
    mn = min(fitted.min(), tgt.min()) - 0.1
    mx = max(fitted.max(), tgt.max()) + 0.1
    ax.scatter(fitted, tgt, color=col, s=30, alpha=0.75, zorder=3)
    ax.plot([mn,mx],[mn,mx], color=BLACK, lw=1.5, ls="--", zorder=4,
            label="Perfect fit")
    for idx in np.argsort(np.abs(resid))[-5:]:
        ax.annotate(labels[idx], (fitted[idx], tgt[idx]),
                    xytext=(4,4), textcoords="offset points",
                    fontsize=6.5, color=GREY)
    ax.text(0.04, 0.96,
            f"R²={r2:.3f}\nOn line = explained by W\nOff line → residual (IV step)",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=col, linewidth=1.0, alpha=0.95))
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

fig_b1.suptitle("Nuisance Functions: f(W) Predicted vs Actual\n"
                "Points on the 45° line are fully explained by controls. "
                "Deviations become the IV residuals.",
                fontsize=11, fontweight="bold", y=1.02)
fig_b1.text(0.5,-0.02,
            "Controls W = [latitude, Africa dummy, malaria]  ·  Ridge  ·  N=62",
            ha="center", fontsize=8.5, color=GREY)
plt.tight_layout()
plt.savefig("fig_nuisance_fitted.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()

##Appendix C
header("APPENDIX C: Instrument Absorption + Africa Split")

order = sorted(CONTROLS_FULL,
               key=lambda c: -abs(np.corrcoef(d_full[c].values, Y_f)[0,1]))
F_seq  = [partial_F(Z_f, D_f, None)]
labs   = ["None"]
curr   = []
for ctrl in order:
    curr.append(ctrl)
    F_seq.append(partial_F(Z_f, D_f, d_full[curr].values))
    labs.append("+"+ctrl[:7])
F_all = partial_F(Z_f, D_f, d_full[CONTROLS_FULL].values)
F_seq.append(F_all); labs.append("All 12")

print("\n  First-stage F absorption sequence:")
for lbl, F in zip(labs, F_seq):
    status = "Strong" if F>10 else ("Moderate" if F>5 else
             ("Weak" if F>1 else "ABSORBED"))
    print(f"    {lbl:<15} F={F:>6.2f}  {status}")

print("\n  Africa vs Non-Africa (explains weighting concern in §6):")
d_sub = base[["shortnam","logpgp95","avexpr","logem4",
              "lat_abst","africa","asia"]].dropna().reset_index(drop=True)
Z_s = d_sub["logem4"].values; D_s = d_sub["avexpr"].values
for mask, name in [(d_sub.africa.values==0,"Non-Africa"),
                   (d_sub.africa.values==1,"Africa only"),
                   (d_sub.asia.values==1,  "Asia only")]:
    m = mask.astype(bool)
    print(f"    {name:<20} n={m.sum():>3}  F={partial_F(Z_s[m],D_s[m],None):>5.1f}")

#Figure: Absorption chart
fig_c, ax_c = plt.subplots(figsize=(13, 5.5))
fig_c.patch.set_facecolor("white")
style_ax(ax_c,
         "Instrument Absorption: First-Stage F as Controls Added Sequentially",
         "Controls (cumulative)", "First-stage F of log settler mortality")

xs_c = np.arange(len(F_seq))
bar_cols = [TEAL if f>10 else (ORANGE if f>5 else RED) for f in F_seq]
ax_c.bar(xs_c, F_seq, color=bar_cols, alpha=0.85, zorder=3)
ax_c.axhline(10, color=BLACK, lw=1.5, ls="--",
             label="F=10 (Stock-Yogo threshold)")
ax_c.set_xticks(xs_c)
ax_c.set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
ax_c.legend(fontsize=9, framealpha=0.95, edgecolor=LGREY)
ax_c.text(0.98, 0.95,
          "Teal: F>10 (strong)\nOrange: F>5 (moderate)\nRed: F<5 (weak/absorbed)",
          transform=ax_c.transAxes, ha="right", va="top", fontsize=9,
          bbox=dict(boxstyle="round,pad=0.4",facecolor="white",
                    edgecolor=LGREY,alpha=0.9))
ax_c.annotate(f"F≈{F_all:.2f}\nABSORBED",
              xy=(len(F_seq)-1, F_all+0.05), xytext=(len(F_seq)-3.5, 3.5),
              fontsize=9, color=RED,
              arrowprops=dict(arrowstyle="->", color=RED, lw=1.0))
fig_c.text(0.5, 0.01,
           "Partial F after partialling out cumulative control set via OLS  ·  N=64",
           ha="center", fontsize=8.5, color=GREY)
plt.tight_layout(rect=[0,0.04,1,1])
plt.savefig("fig_absorption.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()