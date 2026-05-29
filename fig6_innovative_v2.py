# %%
"""
fig6_innovative_v2.py
=====================
Three-panel performance analysis figure for the rice blast digital
technologies systematic review.

KEY PRINCIPLE: Every numeric value mentioned in the manuscript caption
and in-text description is COMPUTED here and PRINTED to console so
you can verify exactly how each number is derived.

Panels:
  A — Violin + strip: performance distribution per technology family
  B — Year × deployment median trend (Lab vs Field) with IQR bands
  C — Dataset size (log) vs accuracy bubble chart

Run:
  python fig6_innovative_v2.py

Outputs:
  outputs/fig/fig6_performance_analysis.png
  outputs/fig/fig6_stats_audit.csv   ← every reported number in one table
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats
warnings.filterwarnings("ignore")

os.makedirs("outputs/fig", exist_ok=True)

# ── rcParams ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "axes.labelsize":   13, "axes.labelweight": "bold",
    "xtick.labelsize":  11, "ytick.labelsize":  11,
    "legend.fontsize":  10, "savefig.dpi": 300,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top":  False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#EBEBEB", "grid.linewidth": 0.7,
})
SK = dict(dpi=300, bbox_inches="tight", facecolor="white")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — VERIFIED PERFORMANCE DATASET
# Source: each value extracted from the abstract of the corresponding paper.
# Papers with no abstract (ref nos. 12,35,36,44,52,55,58,66,70,75,83,84,95)
# are excluded because no numeric extraction is possible.
# Lee et al. 2022 [65] is retained but flagged as RECALL (not accuracy).
# ══════════════════════════════════════════════════════════════════════════════
# Columns: ref, short_label, year, value, metric, arch_family, deployment, dataset_size
# metric   : "Acc" | "mAP" | "Recall"
# arch     : technology family (drives colour in all panels)
# deploy   : "Lab" | "Field"
# dataset_size: number of images; None if not stated in abstract

RAW = [
    # ref   label                  yr    val    metric  arch                      dep     ds
    (1, "Bari et al.",          2021,  98.09, "Acc",
     "CNN – Detection",       "Field", None),
    (2, "Shah et al.",          2023,  99.75, "Acc",
     "CNN – Classification",  "Lab",   2000),
    (4, "Islam et al.",         2021,  92.68, "Acc",
     "CNN – Classification",  "Lab",   None),
    (5, "Lamba et al.",         2022,  97.00, "Acc",
     "CNN – Classification",  "Lab",   None),
    (6, "Sangaiah et al.",      2024,  86.00, "mAP",
     "CNN – Detection",       "Field", None),
    (9, "Yang et al.",          2023,  97.44, "Acc",
     "Transformer",           "Lab",   None),
    (11, "Shrivastava et al.",   2021,  93.11,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (13, "Agbulos et al.",       2021,  90.00,
     "Acc",  "CNN – Detection",       "Lab",   None),
    (15, "Zeng et al.",          2023,  95.57, "Acc",
     "CNN – Classification",  "Lab",   10241),
    (17, "Anandhan & Singh",          2021,  96.00,
     "Acc",  "CNN – Detection",       "Lab",   1500),
    (18, "Joshi et al.",         2022,  93.25,
     "Acc",  "IoT / Edge",            "Field", None),
    (19, "Zhao et al. (ELM)",    2022,  96.82,
     "Acc",  "Spectral / ML",         "Lab",   None),
    (21, "Das et al.",           2023,  90.02,
     "Acc",  "Remote Sensing",        "Lab",   None),
    (22, "Khoiruddin et al.",    2022,  98.00,
     "Acc",  "CNN – Classification",  "Lab",   6000),
    (23, "Feng et al. 2021",     2021,  98.58,
     "Acc",  "Spectral / CNN",        "Lab",   None),
    (24, "Wang J. et al.",       2025,  93.20,
     "Acc",  "CNN – Detection",       "Lab",   None),
    (25, "Liu H. et al.",        2023,  98.64,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (27, "Patil & Kumar",        2021,  92.15,
     "Acc",  "Epidemiological",       "Lab",   None),
    (28, "Dubey & Choubey A",    2023,  97.94,
     "Acc",  "Epidemiological",       "Lab",   None),
    (29, "Dubey & Choubey B",    2023,  97.54,
     "Acc",  "Epidemiological",       "Lab",   None),
    (30, "Cui & Tan",            2023,  93.92,
     "Acc",  "CNN – Classification",  "Lab",   2500),
    (32, "Qiu et al.",           2021,  97.19,
     "Acc",  "CNN – Classification",  "Lab",    175),
    (33, "Zhang Y. et al.",      2023,  99.04,
     "Acc",  "Transformer",           "Lab",   None),
    (34, "Cao et al.",           2024,  84.30,
     "mAP",  "CNN – Detection",       "Lab",   None),
    (37, "Dioses et al.",        2024,  96.00,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (38, "Zhang G. et al.",      2022,  94.75,
     "Acc",  "Spectral / CNN",        "Lab",   None),
    (39, "Fang et al.",          2025,  88.30,
     "mAP",  "CNN – Detection",       "Lab",   None),
    (40, "Zhao RBVI",            2024,  95.90,
     "Acc",  "UAV / Remote Sensing",  "Field", None),
    (41, "Sharma R. et al.",     2021,  98.70,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (43, "Bajpai et al.",        2023,  92.35,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (45, "Roy & Kukreja",        2025,  81.70,
     "Acc",  "Transformer",           "Lab",   None),
    (48, "Zhou (spore)",         2024,  98.00,
     "mAP",  "CNN – Detection",       "Lab",   None),
    (51, "Wanninayake et al.",   2023,  89.00,
     "Acc",  "IoT / Edge",            "Field", None),
    (53, "Pan C. et al.",        2025,  87.52,
     "Acc",  "CNN – Detection",       "Lab",   None),
    (54, "Yuan et al.",          2021,  98.70,
     "Acc",  "Spectral / CNN",        "Lab",   None),
    (56, "Lu et al. (DBN)",      2022,  94.03,
     "Acc",  "CNN – Classification",  "Lab",   1500),
    (57, "Lu et al. (WOACW)",    2022,  99.35,
     "Acc",  "CNN – Classification",  "Lab",   1500),
    (60, "Muslim et al.",        2023,  88.00,
     "Acc",  "CNN – Classification",  "Lab",     20),
    (62, "H.A. et al.",          2023,  91.19,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (65, "Lee et al.",           2022,  66.30,
     "Recall", "Epidemiological",      "Lab",   None),
    (67, "Wang A. et al.",       2024,  96.37,
     "Acc",  "Remote Sensing",        "Field", None),
    (71, "Canlas et al.",        2022,  94.00,
     "Acc",  "IoT / Edge",            "Field", None),
    (73, "Roseno et al.",        2024,  78.84,
     "Acc",  "CNN – Classification",  "Lab",   1305),
    (76, "Jain et al.",          2024,  97.50,
     "Acc",  "CNN – Classification",  "Lab",  30000),
    (77, "Arcila-Diaz et al.",   2025,  92.98,
     "Acc",  "CNN – Classification",  "Lab",   3636),
    (78, "Tepdang & Chamn.",     2023,  99.27,
     "Acc",  "CNN – Classification",  "Lab",   8303),
    (80, "Trinh et al.",         2025,  89.20,
     "Acc",  "CNN – Detection",       "Lab",   None),
    (85, "Altınbılek et al.",   2022,  91.70, "Acc",
     "CNN – Classification",  "Lab",   1569),
    (86, "Annur et al.",         2023,  78.33,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (87, "Lin S. 2025",          2025,  91.40,
     "Acc",  "UAV / Remote Sensing",  "Field", None),
    (88, "Putra et al.",         2022,  98.50,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (90, "Hu et al.",            2025,  98.56,
     "Acc",  "CNN – Classification",  "Lab",  20000),
    (92, "Seelwal et al.",       2022,  96.32,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (94, "Lin S. 2023a",         2023,  99.51,
     "Acc",  "UAV / Remote Sensing",  "Field", None),
    (97, "Yang & Zhang",         2022,  97.40,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (98, "Nithya et al.",        2025,  98.50,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (100, "Kukreja et al.",       2024,  97.97,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (101, "Siddarajamma et al.",  2022,  96.77,
     "Acc",  "Epidemiological",       "Lab",   None),
    (103, "Aziz et al.",          2024,  98.86,
     "Acc",  "CNN – Classification",  "Lab",   8323),
    (105, "Li J. et al.",         2025,  93.10,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (106, "Zhang Z. et al.",      2021,  90.84,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (107, "Yin et al.",           2025,  96.85,
     "Acc",  "Spectral / CNN",        "Lab",   None),
    (108, "Vignesh & Elakya",     2022,  95.30,
     "Acc",  "CNN – Classification",  "Lab",   None),
    (109, "Li C. et al.",         2026,  96.10,
     "mAP",  "CNN – Detection",       "Lab",   None),
]

COLS = ["ref", "label", "year", "value",
        "metric", "arch", "deploy", "dataset_size"]
df = pd.DataFrame(RAW, columns=COLS)

# Exclude Lee et al. from accuracy panels (Recall metric, not comparable)
df_acc = df[df["metric"] != "Recall"].copy()

print("=" * 70)
print("SECTION 1: DATASET OVERVIEW")
print("=" * 70)
print(f"Total verified data points          : {len(df)}")
print(f"Accuracy / mAP points (for panels)  : {len(df_acc)}")
print(f"Excluded (Lee et al. — Recall only) : {len(df) - len(df_acc)}")
print(
    f"Papers with dataset_size recorded   : {df_acc['dataset_size'].notna().sum()}")
print(
    f"Lab studies                         : {(df_acc['deploy'] == 'Lab').sum()}")
print(
    f"Field studies                       : {(df_acc['deploy'] == 'Field').sum()}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — PANEL A STATISTICS
# These feed the text: "CNN median ~96.2%, range 78.3–99.75%", etc.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 2: PANEL A — DISTRIBUTION STATS BY ARCHITECTURE FAMILY")
print("=" * 70)

panel_a_stats = (
    df_acc.groupby("arch")["value"]
    .agg(n="count",
         median="median",
         mean="mean",
         q25=lambda x: np.percentile(x, 25),
         q75=lambda x: np.percentile(x, 75),
         minimum="min",
         maximum="max")
    .round(2)
    .sort_values("median", ascending=False)
)
print(panel_a_stats.to_string())

# Values explicitly cited in manuscript text
print("\n── Values cited in manuscript (Panel A) ──")
for arch in ["CNN – Classification", "Spectral / CNN", "CNN – Detection",
             "Transformer", "Epidemiological"]:
    if arch in panel_a_stats.index:
        r = panel_a_stats.loc[arch]
        print(f"  {arch}")
        print(f"    n={int(r['n'])}, median={r['median']:.1f}%, "
              f"range {r['minimum']:.1f}–{r['maximum']:.1f}%, "
              f"IQR {r['q25']:.1f}–{r['q75']:.1f}%")

# Spectral CNN: "consistently high"
spectral = df_acc[df_acc["arch"] == "Spectral / CNN"]["value"]
print(f"\n  Spectral/CNN n={len(spectral)}, "
      f"median={spectral.median():.1f}%, "
      f"range {spectral.min():.1f}–{spectral.max():.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — PANEL B STATISTICS
# Year × deployment median, IQR, and plateau assessment
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 3: PANEL B — YEAR × DEPLOYMENT TREND")
print("=" * 70)

panel_b_stats = {}
for deploy in ["Lab", "Field"]:
    sub = df_acc[df_acc["deploy"] == deploy]
    yr_stats = (sub.groupby("year")["value"]
                .agg(n="count",
                     median="median",
                     q25=lambda x: np.percentile(x, 25),
                     q75=lambda x: np.percentile(x, 75))
                .round(2))
    panel_b_stats[deploy] = yr_stats
    print(f"\n  {deploy} deployment:")
    print(yr_stats.to_string())

# Overall Lab vs Field medians (for caption)
lab_median = df_acc[df_acc["deploy"] == "Lab"]["value"].median()
field_median = df_acc[df_acc["deploy"] == "Field"]["value"].median()
lab_n = (df_acc["deploy"] == "Lab").sum()
field_n = (df_acc["deploy"] == "Field").sum()
print(f"\n── Overall cited in manuscript (Panel B) ──")
print(f"  Lab   : median={lab_median:.1f}%, n={lab_n}")
print(f"  Field : median={field_median:.1f}%, n={field_n}")

# Plateau check: is there a significant trend in Lab accuracy over years?
lab_data = df_acc[df_acc["deploy"] == "Lab"]
slope, intercept, r_yr, p_yr, se_yr = stats.linregress(
    lab_data["year"], lab_data["value"])
print(f"\n  Lab accuracy trend (linear regression):")
print(f"    slope={slope:.3f}%/yr, r={r_yr:.3f}, p={p_yr:.4f}")
print(f"    → {'Significant trend' if p_yr < 0.05 else 'No significant trend (plateau confirmed)'}")

# Lee et al. recall
lee = df[df["ref"] == 65].iloc[0]
print(f"\n  Lee et al. [65]: {lee['metric']}={lee['value']}% "
      f"(year={lee['year']}, deploy={lee['deploy']})")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — PANEL C STATISTICS
# Dataset size vs accuracy — correlation, trend, specific cited papers
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 4: PANEL C — DATASET SIZE vs ACCURACY")
print("=" * 70)

df_ds = df_acc[df_acc["dataset_size"].notna()].copy()
df_ds["dataset_size"] = df_ds["dataset_size"].astype(float)
print(f"Papers with dataset size: {len(df_ds)}")
print(df_ds[["ref", "label", "year", "value", "arch", "deploy", "dataset_size"]]
      .sort_values("dataset_size").to_string(index=False))

log_ds = np.log10(df_ds["dataset_size"])
r_val, p_val = stats.pearsonr(log_ds, df_ds["value"])
slope_ds, intercept_ds, _, _, _ = stats.linregress(log_ds, df_ds["value"])
print(f"\n── Log-linear trend ──")
print(f"  Pearson r (log10 dataset_size vs accuracy) = {r_val:.3f}")
print(f"  p-value = {p_val:.4f}")
print(f"  slope   = {slope_ds:.3f}  (per 10× increase in dataset size)")
print(f"  → {'Significant' if p_val < 0.05 else 'Non-significant'} at α=0.05")

# Specific papers cited in text
cited_ds = [
    (78, "Tepdang & Chamn. [78]: 99.27% on 8,303 images"),
    (76, "Jain et al. [76]: 97.5% on 30,000 images"),
    (60, "Muslim et al. [60]: 88.0% on 20 images"),
    (73, "Roseno et al. [73]: 78.84% on 1,305 images"),
]
print("\n── Specific papers cited in text (Panel C) ──")
for ref_no, desc in cited_ds:
    row = df_ds[df_ds["ref"] == ref_no]
    if not row.empty:
        r = row.iloc[0]
        print(f"  [ref {ref_no}] {r['label']}: "
              f"value={r['value']}%, dataset={int(r['dataset_size'])} → {desc}")
    else:
        print(f"  [ref {ref_no}] NOT in dataset_size subset — check RAW data")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — EXPORT AUDIT TABLE
# Every number that appears in caption or text, with its derivation
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 5: EXPORTING AUDIT TABLE → outputs/fig/fig6_stats_audit.csv")
print("=" * 70)

audit_rows = []

# Panel A rows
for arch in panel_a_stats.index:
    r = panel_a_stats.loc[arch]
    audit_rows.append({
        "panel": "A", "statistic": f"{arch} median",
        "value": r["median"], "n": int(r["n"]),
        "derivation": f"median of all Acc/mAP values for arch={arch}"
    })
    audit_rows.append({
        "panel": "A", "statistic": f"{arch} range",
        "value": f"{r['minimum']}–{r['maximum']}", "n": int(r["n"]),
        "derivation": f"min/max for arch={arch}"
    })

# Panel B rows
for deploy in ["Lab", "Field"]:
    yr_stats = panel_b_stats[deploy]
    for yr in yr_stats.index:
        audit_rows.append({
            "panel": "B",
            "statistic": f"{deploy} median accuracy {yr}",
            "value": yr_stats.loc[yr, "median"],
            "n": int(yr_stats.loc[yr, "n"]),
            "derivation": f"median of {deploy} Acc values for year={yr}"
        })
audit_rows.append({
    "panel": "B", "statistic": "Lab overall median",
    "value": round(lab_median, 2), "n": lab_n,
    "derivation": "median of all Lab accuracy values"
})
audit_rows.append({
    "panel": "B", "statistic": "Field overall median",
    "value": round(field_median, 2), "n": field_n,
    "derivation": "median of all Field accuracy values"
})
audit_rows.append({
    "panel": "B", "statistic": "Lab trend slope (%/yr)",
    "value": round(slope, 3), "n": lab_n,
    "derivation": f"linregress(year, Lab accuracy): r={r_yr:.3f}, p={p_yr:.4f}"
})

# Panel C rows
audit_rows.append({
    "panel": "C", "statistic": "Pearson r (log10 dataset vs accuracy)",
    "value": round(r_val, 3), "n": len(df_ds),
    "derivation": f"scipy.stats.pearsonr(log10(dataset_size), accuracy)"
})
audit_rows.append({
    "panel": "C", "statistic": "Log-linear slope",
    "value": round(slope_ds, 3), "n": len(df_ds),
    "derivation": "per 10× increase in dataset size"
})
audit_rows.append({
    "panel": "C", "statistic": "p-value (Pearson)",
    "value": round(p_val, 4), "n": len(df_ds),
    "derivation": "two-tailed p from pearsonr"
})

df_audit = pd.DataFrame(audit_rows)
df_audit.to_csv("outputs/fig/fig6_stats_audit.csv", index=False)
print(df_audit.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — DRAW FIGURE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 6: DRAWING FIGURE")
print("=" * 70)

ARCH_ORDER = panel_a_stats.index.tolist()   # sorted by median desc

ARCH_COL = {
    "CNN – Classification":  "#1565C0",
    "CNN – Detection":       "#0288D1",
    "Transformer":           "#6A1B9A",
    "Spectral / CNN":        "#00897B",
    "Spectral / ML":         "#26A69A",
    "Remote Sensing":        "#43A047",
    "UAV / Remote Sensing":  "#E65100",
    "IoT / Edge":            "#AD1457",
    "Epidemiological":       "#C62828",
}
DEPLOY_COL = {"Lab": "#1565C0", "Field": "#E65100"}

fig = plt.figure(figsize=(18, 7))
gs = GridSpec(1, 3, figure=fig, wspace=0.40)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])

# ── PANEL A ──────────────────────────────────────────────────────────────────
parts = ax1.violinplot(
    [df_acc[df_acc["arch"] == a]["value"].values for a in ARCH_ORDER],
    positions=range(len(ARCH_ORDER)),
    vert=False, widths=0.7, showmedians=True, showextrema=True)

for i, (pc, a) in enumerate(zip(parts["bodies"], ARCH_ORDER)):
    pc.set_facecolor(ARCH_COL.get(a, "#888"))
    pc.set_alpha(0.40)
for part in ["cmedians", "cmaxes", "cmins", "cbars"]:
    parts[part].set_color("#333333")
    parts[part].set_linewidth(1.5)
parts["cmedians"].set_linewidth(2.8)

rng = np.random.default_rng(42)
for i, a in enumerate(ARCH_ORDER):
    vals = df_acc[df_acc["arch"] == a]["value"].values
    jit = rng.uniform(-0.18, 0.18, len(vals))
    ax1.scatter(vals, i + jit,
                color=ARCH_COL.get(a, "#888"), s=38,
                alpha=0.78, edgecolors="white", linewidth=0.8, zorder=5)

ax1.set_yticks(range(len(ARCH_ORDER)))
ax1.set_yticklabels(ARCH_ORDER, fontsize=11, fontweight="bold")
ax1.set_xlabel("Reported Accuracy / mAP (%)", fontweight="bold")
ax1.set_xlim(63, 104)
ax1.axvline(90, color="#AAAAAA", lw=1.2, ls="--", alpha=0.7)
ax1.text(90.4, len(ARCH_ORDER) - 0.6, "90%", fontsize=9, color="#AAAAAA")
ax1.set_title("(A)", loc="left", fontweight="bold", fontsize=13)

# Median annotation on each violin
for i, a in enumerate(ARCH_ORDER):
    med = panel_a_stats.loc[a, "median"]
    n = int(panel_a_stats.loc[a, "n"])
    ax1.text(63.5, i, f"n={n}\nmed={med:.1f}%",
             va="center", fontsize=7.5, color="#444",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

ax1.grid(axis="x", zorder=0)
ax1.grid(axis="y", visible=False)

# ── PANEL B ──────────────────────────────────────────────────────────────────
for deploy, col, mkr, ls in [("Lab",   "#1565C0", "o", "-"),
                             ("Field", "#E65100", "D", "--")]:
    yr_s = panel_b_stats[deploy]
    years = yr_s.index.tolist()
    ax2.fill_between(years, yr_s["q25"], yr_s["q75"],
                     color=col, alpha=0.14)
    n_total = int(df_acc[df_acc["deploy"] == deploy].shape[0])
    ax2.plot(years, yr_s["median"],
             color=col, marker=mkr, markersize=9, lw=2.5, ls=ls,
             markerfacecolor="white", markeredgewidth=2.2, markeredgecolor=col,
             label=f"{deploy} (n={n_total})", zorder=5)
    for yr, med, n in zip(years, yr_s["median"], yr_s["n"]):
        ax2.annotate(f"{med:.1f}\n(n={int(n)})", (yr, med),
                     textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=8, fontweight="bold", color=col)

# Lee et al. recall
ax2.scatter([2022], [66.3], color="#C62828", marker="^",
            s=110, zorder=6, edgecolors="white", lw=1.5,
            label="Lee et al. [65] (recall: 66.3%)")
ax2.annotate("Lee et al. [65]\nrecall only",
             (2022, 66.3), textcoords="offset points", xytext=(14, -20),
             fontsize=8, color="#C62828", fontstyle="italic",
             arrowprops=dict(arrowstyle="->", color="#C62828", lw=0.9))

ax2.set_xlabel("Publication Year", fontweight="bold")
ax2.set_ylabel("Reported Accuracy (%)", fontweight="bold")
ax2.set_xlim(2020.5, 2026.7)
ax2.set_ylim(58, 106)
ax2.set_xticks([2021, 2022, 2023, 2024, 2025, 2026])
ax2.axhline(90, color="#AAAAAA", lw=1, ls=":", alpha=0.6)

# Plateau annotation derived from regression
sig_label = ("No significant trend" if p_yr >= 0.05 else "Significant trend")
ax2.text(0.99, 0.03,
         f"Lab trend: slope={slope:.2f}%/yr\nr={r_yr:.2f}, p={p_yr:.3f}\n({sig_label})",
         transform=ax2.transAxes, fontsize=8, color="#555",
         ha="right", va="bottom",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCC", alpha=0.88))
ax2.legend(
    fontsize=9,
    framealpha=0.92,
    edgecolor="#CCCCCC",
    loc="center right",
    bbox_to_anchor=(0.99, 0.3)
)
ax2.set_title("(B)", loc="left", fontweight="bold", fontsize=13)
ax2.grid(axis="y", zorder=0)
ax2.grid(axis="x", visible=False)

# ── PANEL C ──────────────────────────────────────────────────────────────────
for arch in df_ds["arch"].unique():
    sub = df_ds[df_ds["arch"] == arch]
    ax3.scatter(sub["dataset_size"], sub["value"],
                c=ARCH_COL.get(arch, "#888"),
                s=sub["dataset_size"].apply(lambda x: min(x / 30 + 55, 650)),
                alpha=0.80, edgecolors="white", linewidth=1.2, zorder=5,
                label=arch)

# Annotate every point
for _, row in df_ds.iterrows():
    ax3.annotate(f"[{int(row['ref'])}] {row['label'].split('(')[0].strip()}",
                 (row["dataset_size"], row["value"]),
                 textcoords="offset points", xytext=(5, 3),
                 fontsize=6.8, color="#333", fontstyle="italic")

# Log-trend line — r and p computed above
xs_log = np.linspace(np.log10(df_ds["dataset_size"].min()),
                     np.log10(df_ds["dataset_size"].max()), 200)
ys_trend = slope_ds * xs_log + intercept_ds
ax3.plot(10**xs_log, ys_trend, "--", color="#888888",
         lw=1.8, alpha=0.75,
         label=f"Log trend: r={r_val:.2f}, p={p_val:.3f}")

ax3.set_xscale("log")
ax3.set_xlabel("Dataset Size (images, log scale)", fontweight="bold")
ax3.set_ylabel("Reported Accuracy (%)", fontweight="bold")
ax3.set_xlim(50, 55000)
ax3.set_ylim(74, 103)
ax3.axhline(90, color="#AAAAAA", lw=1, ls=":", alpha=0.6)
ax3.legend(
    fontsize=8,
    framealpha=0.9,
    edgecolor="#CCC",
    loc="center",
    bbox_to_anchor=(0.82, 0.45)
)
ax3.set_title("(C)", loc="left", fontweight="bold", fontsize=13)

n_ds_note = f"n={len(df_ds)} papers with extractable dataset size"
ax3.text(0.02, 0.02, n_ds_note, transform=ax3.transAxes,
         fontsize=8.5, color="#666", va="bottom",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCC", alpha=0.85))
ax3.grid(axis="y", zorder=0)
ax3.grid(axis="x", visible=False)

plt.tight_layout(pad=2)
plt.savefig("outputs/fig/fig6_performance_analysis.png", **SK)
plt.close()
print("Figure saved → outputs/fig/fig6_performance_analysis.png")
print("Audit CSV  saved → outputs/fig/fig6_stats_audit.csv")

# %%
