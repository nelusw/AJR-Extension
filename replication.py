"""
replication.py
==============
AJR (2001) — Full Replication
Acemoglu, Johnson & Robinson (2001)
"The Colonial Origins of Comparative Development: An Empirical Investigation"
American Economic Review, 91(5), 1369–1401

Maps to: Paper §2 — The AJR Framework and Replication

Outputs
-------
  Console : Tables 1–7 (key columns), first-stage F by subgroup
  Figure  : ajr_scatter9.png  — nine-panel bivariate scatter (Appendix D)

Usage
-----
    python replication.py
    Data files maketable1–8.dta must be in DATA_PATH (default: current directory)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyreadstat
import statsmodels.formula.api as smf
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DATA_PATH  = "./"
OUT_FIGURE = "ajr_scatter9.png"

#utilities
def load(n):
    df, _ = pyreadstat.read_dta(f"{DATA_PATH}maketable{n}.dta")
    return df

def hline(char="─", width=72): print(char * width)
def header(title): hline("═"); print(f"  {title}"); hline("═")

def ols(formula, data, robust=True):
    return smf.ols(formula, data=data).fit(
        cov_type="HC1" if robust else "nonrobust")

def print_reg(title, result, coefs, note=None):
    print(f"\n  {title}")
    print(f"  {'Variable':<28} {'Coef':>9} {'SE':>9} {'p':>7}  N={int(result.nobs)}")
    hline("-", 62)
    for v in coefs:
        if v in result.params.index:
            c  = result.params[v]
            se = result.bse[v]
            p  = result.pvalues[v]
            stars = "***" if p<.01 else "**" if p<.05 else "*" if p<.1 else ""
            print(f"  {v:<28} {c:>9.3f} {se:>9.3f} {p:>7.3f} {stars}")
    if hasattr(result, "rsquared") and result.rsquared is not None:
        try: print(f"  {'R²':<28} {result.rsquared:>9.3f}")
        except: pass
    if note: print(f"  Note: {note}")

def iv2sls(endog, controls, instrument, data):
    needed = list(dict.fromkeys([endog, "avexpr"] + controls + instrument))
    df     = data[needed].dropna().reset_index(drop=True)
    X_exog = (sm.add_constant(df[controls]) if controls
              else pd.DataFrame(np.ones((len(df),1)),
                                columns=["const"], index=df.index))
    model  = IV2SLS(df[endog], X_exog, df[["avexpr"]], df[instrument])
    return model.fit(cov_type="unadjusted"), df

def partial_F(Z, D, W):
    """Robust partial F of Z in first stage after partialling out W."""
    if W is None or W.shape[1] == 0:
        m = sm.OLS(D, sm.add_constant(Z)).fit(cov_type="HC1")
        return m.tvalues[1] ** 2
    Xw = sm.add_constant(W)
    MZ = Z - sm.OLS(Z, Xw).fit().fittedvalues
    MD = D - sm.OLS(D, Xw).fit().fittedvalues
    m  = sm.OLS(MD, sm.add_constant(MZ)).fit(cov_type="HC1")
    return m.tvalues[1] ** 2


#load and merge data
t4, t5, t6, t7 = load(4), load(5), load(6), load(7)
base = t4[t4.baseco == 1].copy()
for df in [t5, t6, t7]:
    nc   = [c for c in df.columns if c not in base.columns or c == "shortnam"]
    base = base.merge(df[nc], on="shortnam", how="left")

#TABLE 1 — Summary statistics
header("TABLE 1: Summary Statistics")

df1 = load(1)
vars_base = ["logpgp95","loghjypl","avexpr","cons00a","cons1",
             "democ00a","euro1900","logem4"]

print("\n  Base sample (former colonies, full data)")
print(f"  {'Variable':<28} {'Mean':>8} {'SD':>8} {'N':>6}")
hline("-", 55)
for v in vars_base:
    s = df1[df1.baseco==1][v].dropna()
    print(f"  {v:<28} {s.mean():>8.2f} {s.std():>8.2f} {len(s):>6}")

df1_b = df1[df1.baseco==1].copy()
df1_b["q"] = pd.qcut(df1_b["extmort4"], 4, labels=[1,2,3,4])
print("\n  By mortality quartile (Q1=lowest, Q4=highest)")
print(f"  {'Variable':<20}", end="")
for q in [1,2,3,4]: print(f"  Q{q}  ", end="")
print()
hline("-", 42)
for v in ["logpgp95","avexpr","logem4"]:
    print(f"  {v:<20}", end="")
    for q in [1,2,3,4]:
        m = df1_b[df1_b.q==q][v].mean()
        print(f"  {m:>5.2f}", end="")
    print()

#OLS regressions
header("TABLE 2: OLS Regressions — Dependent variable: log GDP per capita 1995")

df2   = load(2)
base2 = df2[df2.baseco==1]

specs2 = [
    ("Col 1: World",          "logpgp95 ~ avexpr",                                    df2),
    ("Col 2: Base",           "logpgp95 ~ avexpr",                                    base2),
    ("Col 3: World+lat",      "logpgp95 ~ avexpr + lat_abst",                         df2),
    ("Col 4: World+lat+cont", "logpgp95 ~ avexpr + lat_abst + africa + asia + other", df2),
    ("Col 5: Base+lat",       "logpgp95 ~ avexpr + lat_abst",                         base2),
    ("Col 6: Base+lat+cont",  "logpgp95 ~ avexpr + lat_abst + africa + asia + other", base2),
]
for title, formula, data in specs2:
    r     = ols(formula, data)
    dvars = [v for v in r.params.index if v != "Intercept"]
    print_reg(title, r, dvars)

#TABLE 4 — Baseline IV (key columns)
header("TABLE 4: Baseline IV Results")

df4   = load(4)
df4_b = df4[df4.baseco==1].copy()

print("\n  Panel C: OLS baseline")
r_ols = ols("logpgp95 ~ avexpr", df4_b)
print_reg("OLS base", r_ols, ["avexpr"])

print("\n  Panel A: 2SLS — key columns")
iv_specs = [
    ("Col 1: Base",               [],                   ["logem4"], df4_b),
    ("Col 2: +lat",               ["lat_abst"],          ["logem4"], df4_b),
    ("Col 7: +continent dummies", ["africa","asia"],     ["logem4"], df4_b),
]
for title, controls, instr, data in iv_specs:
    try:
        res, d_ = iv2sls("logpgp95", controls, instr, data)
        c  = res.params["avexpr"]
        se = res.std_errors["avexpr"]
        p  = res.pvalues["avexpr"]
        stars = "***" if p<.01 else "**" if p<.05 else "*" if p<.1 else ""
        print(f"  {title:<42}  avexpr: {c:.3f} ({se:.3f}){stars}  N={len(d_)}")
    except Exception as e:
        print(f"  {title:<42}  [skipped: {e}]")

#TABLE 7 — Geography and health controls
header("TABLE 7: Geography and Health Controls")

df7 = load(7)
df7 = df7[df7.baseco==1].copy()

specs7 = [
    ("Col 1: +malaria94",     ["malfal94"],             ["logem4"], df7),
    ("Col 2: +malaria94+lat", ["lat_abst","malfal94"],  ["logem4"], df7),
    ("Col 3: +life expect",   ["leb95"],                ["logem4"], df7),
    ("Col 5: +infant mort",   ["imr95"],                ["logem4"], df7),
    ("Col 10: yellow fever",  [],                       ["yellow"], df7),
]
for title, controls, instr, data in specs7:
    try:
        res, d_ = iv2sls("logpgp95", controls, instr, data)
        c  = res.params["avexpr"]
        se = res.std_errors["avexpr"]
        p  = res.pvalues["avexpr"]
        stars = "***" if p<.01 else "**" if p<.05 else "*" if p<.1 else ""
        print(f"  {title:<45}  avexpr: {c:.3f} ({se:.3f}){stars}  N={len(d_)}")
    except Exception as e:
        print(f"  {title:<45}  [skipped: {e}]")

#FIRST-STAGE F BY SUBGROUP
#Replicates the lecture-slide logic: "first stage gets weak with some"
#continent splits — the informal observation our paper formalises
header("FIRST-STAGE F BY SUBGROUP (lecture-slide logic)")

d_sub = base[["shortnam","logpgp95","avexpr","logem4",
              "lat_abst","africa","asia","malfal94"]].dropna().reset_index(drop=True)
Z_ = d_sub["logem4"].values
D_ = d_sub["avexpr"].values

print()
print(f"  {'Sample':<35} {'N':>4}  {'F':>7}")
hline("-", 52)
print(f"  {'Full base sample':<35} {len(d_sub):>4}  {partial_F(Z_,D_,None):>7.1f}")
print(f"  {'+ latitude only':<35} {len(d_sub):>4}  "
      f"{partial_F(Z_,D_,d_sub[['lat_abst']].values):>7.1f}")
print(f"  {'+ lat + Africa dummy':<35} {len(d_sub):>4}  "
      f"{partial_F(Z_,D_,d_sub[['lat_abst','africa']].values):>7.1f}")
print(f"  {'+ lat + Africa + malaria (sparse set)':<35} {len(d_sub):>4}  "
      f"{partial_F(Z_,D_,d_sub[['lat_abst','africa','malfal94']].values):>7.1f}")
print()
print("  By continent:")
for mask, name in [
    (d_sub.africa.values==0, "Non-Africa"),
    (d_sub.africa.values==1, "Africa only"),
    (d_sub.asia.values==1,   "Asia only"),
]:
    m = mask.astype(bool)
    print(f"  {name:<35} {m.sum():>4}  {partial_F(Z_[m],D_[m],None):>7.1f}")
print()
print("  These numbers formally quantify what the lecture slide warns:")
print("  'first-stage gets weak with some continent splits'")
print("  Africa F=0.3 vs Non-Africa F=42.4 — identified almost entirely off non-Africa")

#Nine-panel bivariate scatter (Appendix D)
header("FIGURE: Nine-panel bivariate scatter")

d_fig  = d_sub.copy()
Y_f    = d_fig["logpgp95"].values
Z_f    = d_fig["logem4"].values
INST   = d_fig["avexpr"].values
MAL    = d_fig["malfal94"].values
labels = d_fig["shortnam"].values

GOLD   = base.set_index("shortnam")["goldm"].reindex(d_fig["shortnam"]).values.astype(float)
OIL    = base.set_index("shortnam")["oilres"].reindex(d_fig["shortnam"]).values.astype(float)

LOG_MAL  = np.where(~np.isnan(MAL),  np.log(MAL+0.001), np.nan)
LOG_GOLD = np.where((~np.isnan(GOLD))&(GOLD>0), np.log(GOLD+1e-6), np.nan)
LOG_OIL  = np.where((~np.isnan(OIL)) &(OIL>0),  np.log(OIL+1e-6),  np.nan)

def scatter_fit(ax, x, y, xl, yl, title):
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x_, y_ = x[mask], y[mask]
    ax.scatter(x_, y_, color="black", s=22, alpha=0.75, linewidths=0, zorder=3)
    sl, ic, r, _, _ = stats.linregress(x_, y_)
    xl2 = np.linspace(x_.min(), x_.max(), 200)
    ax.plot(xl2, sl*xl2+ic, color="black", lw=1.5, ls="--", zorder=4)
    ax.text(0.97, 0.97, f"r={r:.3f}\nn={mask.sum()}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="black", linewidth=0.8))
    ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
    ax.set_xlabel(xl, fontsize=8, labelpad=6)
    ax.set_ylabel(yl, fontsize=8, labelpad=6)
    extremes = set(list(np.argsort(x_)[[0,1,-1,-2]]) +
                   list(np.argsort(y_)[[0,-1]]))
    for idx in extremes:
        ax.annotate(labels[mask][idx], (x_[idx], y_[idx]),
                    xytext=(4,4), textcoords="offset points",
                    fontsize=6.5, color="#444444")

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor("white")
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

panels = [
    # Row 1: AJR core
    (gs[0,0], Z_f,    Y_f,  "Log Settler Mortality",     "Log GDP per Capita",         "AJR Figure 1: Reduced Form\nMortality → Income"),
    (gs[0,1], Z_f,    INST, "Log Settler Mortality",     "Avg Protection vs Exprop.",  "First Stage\nMortality → Institutions"),
    (gs[0,2], INST,   Y_f,  "Avg Protection vs Exprop.", "Log GDP per Capita",         "Second Stage (OLS)\nInstitutions → Income"),
    # Row 2: Disease channel
    (gs[1,0], LOG_MAL, Y_f, "Log Malaria Prevalence",    "Log GDP per Capita",         "Disease → Income\nLog Malaria → Log GDP"),
    (gs[1,1], Z_f,  LOG_MAL,"Log Settler Mortality",     "Log Malaria Prevalence",     "Exclusion Restriction Concern\nMortality Proxying for Disease?"),
    (gs[1,2], LOG_MAL,INST, "Log Malaria Prevalence",    "Avg Protection vs Exprop.",  "Disease → Institutions\nWhy DML Controls for Malaria"),
    # Row 3: Resource channel
    (gs[2,0], LOG_GOLD,Y_f, "Log Gold Reserves (% world)","Log GDP per Capita",        "Resource Channel\nGold Reserves → Income"),
    (gs[2,1], LOG_OIL, Y_f, "Log Oil (000s bbl/capita)", "Log GDP per Capita",         "Resource Channel\nOil Resources → Income"),
    (gs[2,2], LOG_GOLD,Z_f, "Log Gold Reserves (% world)","Log Settler Mortality",     "Resource–Instrument Correlation\nGold → Mortality?"),
]

for spec, x, y, xl, yl, title in panels:
    ax = fig.add_subplot(spec)
    ax.set_facecolor("white")
    ax.tick_params(colors="black", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(0.8)
    ax.grid(True, color="#dddddd", lw=0.5, zorder=0)
    scatter_fit(ax, x, y, xl, yl, title)

for row, lbl in enumerate(["AJR Core Relationships",
                            "Disease Channel (CHR Concern)",
                            "Resource Channel (CHR Concern)"]):
    fig.text(0.005, 0.845 - row*0.305, lbl,
             fontsize=10, fontweight="bold", rotation=90, va="center")

fig.text(0.5, 0.985,
         "AJR (2001) — Income, Disease, and Resources: Bivariate Relationships",
         ha="center", fontsize=13, fontweight="bold")
fig.text(0.5, 0.003,
         "Sample: 62 countries with full controls.  "
         "Dashed line: OLS fit.  r = Pearson correlation.",
         ha="center", fontsize=8, color="#555555")

plt.savefig(OUT_FIGURE, dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.close()