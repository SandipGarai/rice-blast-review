# %%
import os
import warnings
import re
import itertools
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import seaborn as sns
import networkx as nx
from collections import Counter

warnings.filterwarnings("ignore")
os.makedirs("outputs/fig", exist_ok=True)

# ── Global rcParams ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":           "DejaVu Sans",
    "axes.titlesize":        13,
    "axes.titleweight":      "bold",
    "axes.labelsize":        13,
    "axes.labelweight":      "bold",
    "xtick.labelsize":       12,
    "ytick.labelsize":       12,
    "legend.fontsize":       11,
    "legend.title_fontsize": 12,
    "savefig.dpi":           300,
    "figure.facecolor":      "white",
    "axes.facecolor":        "white",
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "axes.grid":             True,
    "grid.color":            "#E8E8E8",
    "grid.linewidth":        0.7,
})
SK = dict(dpi=300, bbox_inches="tight", facecolor="white")

# ── Palettes ──────────────────────────────────────────────────────────────────
BLUE6 = ["#003F88", "#0066CC", "#2196F3", "#64B5F6", "#90CAF9", "#BBDEFB"]
TEAL6 = ["#004D40", "#00796B", "#009688", "#26A69A", "#80CBC4", "#B2DFDB"]
YEAR_C = ["#1A237E", "#1565C0", "#0288D1", "#00ACC1", "#43A047", "#F57F17"]

# ── Load data ─────────────────────────────────────────────────────────────────
df_bib = pd.read_csv("prisma_01_after_dedup.csv",   low_memory=False)
df_pass = pd.read_csv("prisma_03_screened_pass.csv",  low_memory=False)
df_inc = pd.read_excel("prisma_05_included_final.xlsx")
df_gaps = pd.read_csv("research_gaps.csv")
df_top = pd.read_csv("top_cited_papers.csv")

for d in [df_bib, df_pass, df_inc]:
    d["Year"] = pd.to_numeric(
        d.get("Year", pd.Series(dtype=float)), errors="coerce")

df_inc_yr = df_inc[df_inc["Year"].between(2021, 2026)]

TECH_CATS = {
    "AI / ML / DL":       ["machine learning", "deep learning", "artificial intelligence",
                           "neural network", "random forest", "support vector"],
    "CNN / Image Models": ["convolutional", "cnn", "yolo", "resnet", "vgg", "inception",
                           "efficientnet", "mobilenet", "densenet", "alexnet", "transfer learning"],
    "Remote Sensing":     ["remote sensing", "satellite", "hyperspectral", "multispectral",
                           "ndvi", "spectral imaging", "sentinel", "lidar"],
    "UAV / Drone":        ["uav", "drone", "unmanned aerial", "aerial image"],
    "IoT / Sensors":      ["iot", "internet of things", "sensor", "wireless sensor", "edge computing"],
    "GAN / Generative":   ["generative adversarial", "gan", "data augmentation"],
    "Explainable AI":     ["explainable ai", "xai", "shap", "lime", "grad-cam", "interpretab"],
    "Decision Support":   ["decision support", "precision agriculture", "mobile app", "smartphone"],
}

corpus_inc = (df_inc["Abstract"].fillna("") + " " +
              df_inc["Title"].fillna("")).str.lower()
corpus_pass = (df_pass["Abstract"].fillna("") + " " +
               df_pass["Title"].fillna("")).str.lower()


def count_tech(df_in, cats):
    corpus = (df_in["Abstract"].fillna("") + " " +
              df_in["Title"].fillna("")).str.lower()
    return {c: corpus.apply(lambda t: any(k in t for k in kws)).sum()
            for c, kws in cats.items()}


# ═════════════════════════════════════════════════════════════════════════════
# FIG 1 — Publication trend
# REQUEST: panel titles RESTORED for this figure only
# ═════════════════════════════════════════════════════════════════════════════
yr_all = df_bib["Year"].value_counts().sort_index()
yr_all = yr_all[(yr_all.index >= 2021) & (yr_all.index <= 2026)]
yr_inc = df_inc_yr["Year"].value_counts().sort_index()
xs = yr_all.index.astype(int).tolist()
x_pos = np.arange(len(xs))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.bar(x_pos, yr_all.values, color=YEAR_C,
        width=0.55, edgecolor="white", lw=1, zorder=3)
ax1.bar(x_pos, [yr_inc.get(y, 0) for y in xs],
        color=TEAL6[:len(xs)], width=0.55, edgecolor="white", lw=1, alpha=0.85, zorder=4)
for x, v in zip(x_pos, yr_all.values):
    ax1.text(x, v+5, str(v), ha="center", fontsize=11,
             fontweight="bold", color="#1A1A1A")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([str(y) for y in xs], fontsize=12, fontweight="bold")
ax1.set_xlabel("Year", fontweight="bold")
ax1.set_ylabel("Number of Records", fontweight="bold")
# ── TITLES RESTORED for Fig 1 only ──
ax1.set_title("Annual Publication Output (2021–2026)",
              fontweight="bold", fontsize=13)
p1 = mpatches.Patch(color=YEAR_C[2],   label="Deduplicated pool (n = 1,578)")
p2 = mpatches.Patch(color=TEAL6[2], alpha=0.85,
                    label="Included in review (n = 109)")
ax1.legend(handles=[p1, p2], fontsize=10, framealpha=0.9, edgecolor="#CCCCCC")
ax1.set_ylim(0, max(yr_all.values) * 1.22)
ax1.grid(axis="y", zorder=0)
ax1.grid(axis="x", visible=False)

cum = yr_all.cumsum()
ax2.fill_between(xs, cum.values, alpha=0.12, color="#1565C0")
ax2.plot(xs, cum.values, color="#1565C0", marker="o", markersize=10, lw=2.8,
         markerfacecolor="white", markeredgewidth=2.5, markeredgecolor="#1565C0", zorder=5)
for x, y in zip(xs, cum.values):
    ax2.annotate(str(y), (x, y), textcoords="offset points",
                 xytext=(0, 11), ha="center", fontsize=11, fontweight="bold", color="#1565C0")
ax2.set_xlabel("Year", fontweight="bold")
ax2.set_ylabel("Cumulative Records", fontweight="bold")
# ── TITLE RESTORED ──
ax2.set_title("Cumulative Publications (2021–2026)",
              fontweight="bold", fontsize=13)
ax2.set_xticks(xs)
ax2.set_xticklabels([str(y) for y in xs], fontsize=12, fontweight="bold")
ax2.grid(axis="y", zorder=0)
ax2.grid(axis="x", visible=False)

plt.tight_layout(pad=2.5)
plt.savefig("outputs/fig/fig1_publication_trend.png", **SK)
plt.close()
print("Fig 1 saved")

# ═════════════════════════════════════════════════════════════════════════════
# FIG 2 — PRISMA flow  (unchanged from v2, NO title)
# ═════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(13, 15))
ax.set_xlim(0, 12)
ax.set_ylim(0, 14)
ax.axis("off")


def box(ax, x, y, w, h, txt, fc="#EBF5FF", ec="#1565C0",
        fs=10, fw="normal", tc="#1A1A1A", lw=1.8):
    r = mpatches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.1",
                                fc=fc, ec=ec, lw=lw, zorder=3)
    ax.add_patch(r)
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, fontweight=fw,
            color=tc, zorder=4, multialignment="center",
            bbox=dict(boxstyle="square,pad=0", fc="none", ec="none"))


def arr(ax, x1, y1, x2, y2, col="#555555"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, mutation_scale=20))


for lbl, yc in [("IDENTIFICATION", 13.1), ("SCREENING", 10.6),
                ("ELIGIBILITY", 8.15), ("INCLUDED", 5.7)]:
    ax.text(0.38, yc, lbl, ha="center", va="center", fontsize=9, fontweight="bold",
            color="white", rotation=90,
            bbox=dict(boxstyle="round,pad=0.45", fc="#1565C0", ec="#1565C0"))

dbs = [(2.0, "PubMed\nn=15"), (3.9, "Google Scholar\nn=920"),
       (5.8, "Scopus\nn=121"), (7.7, "Semantic Scholar\nn=1,000")]
for dx, dl in dbs:
    box(ax, dx, 13.4, 1.6, 0.75, dl, fc="#E3F2FD", ec="#1565C0", fs=9, fw="bold")
    ax.annotate("", xy=(dx, 12.6), xytext=(dx, 13.0),
                arrowprops=dict(arrowstyle="-", color="#888", lw=1.2))
mx = (dbs[0][0]+dbs[-1][0])/2
ax.plot([dbs[0][0], dbs[-1][0]], [12.6, 12.6], color="#888", lw=1.2)
arr(ax, mx, 12.6, mx, 12.25)
box(ax, mx, 12.0, 3.5, 0.55, "Records identified\nn = 2,056",
    fc="#1565C0", ec="#1565C0", fs=11, fw="bold", tc="white")
box(ax, 10.5, 11.3, 2.8, 0.6, "Duplicates removed\nn = 478",
    fc="#FFEBEE", ec="#C62828", fs=9)
ax.plot([mx+1.75, 10.5-1.4], [11.3, 11.3], color="#C62828", lw=1.2)
arr(ax, mx, 11.7, mx, 11.3)
box(ax, mx, 11.0, 3.5, 0.55, "After deduplication\nn = 1,578",
    fc="#E8F5E9", ec="#2E7D32", fs=11, fw="bold", tc="#1A1A1A")
arr(ax, mx, 10.72, mx, 10.28)
box(ax, 10.5, 10.0, 2.8, 0.55, "Type/year filter\nn = 485 removed",
    fc="#FFEBEE", ec="#C62828", fs=9)
ax.plot([mx+1.75, 10.5-1.4], [10.0, 10.0], color="#C62828", lw=1.2)
box(ax, mx, 9.75, 3.5, 0.55, "Records screened\nn = 1,093",
    fc="#E8F5E9", ec="#2E7D32", fs=11, fw="bold", tc="#1A1A1A")
arr(ax, mx, 9.47, mx, 8.97)
box(ax, 10.5, 8.62, 2.8, 0.7, "Excluded (title/abstract)\nn = 773\n(no blast + no digital tech)",
    fc="#FFEBEE", ec="#C62828", fs=8.5)
ax.plot([mx+1.75, 10.5-1.4], [8.62, 8.62], color="#C62828", lw=1.2)
box(ax, mx, 8.5, 3.5, 0.55, "Full texts sought\nn = 320",
    fc="#FFF8E1", ec="#F57F17", fs=11, fw="bold", tc="#1A1A1A")
arr(ax, mx, 8.22, mx, 7.72)
box(ax, 10.5, 7.45, 2.8, 0.55, "Not retrieved\n(≈10 paywalled)",
    fc="#FFEBEE", ec="#C62828", fs=9)
ax.plot([mx+1.75, 10.5-1.4], [7.45, 7.45], color="#C62828", lw=1.2)
box(ax, mx, 7.25, 3.5, 0.55, "Full texts assessed\nn = 320",
    fc="#FFF8E1", ec="#F57F17", fs=11, fw="bold", tc="#1A1A1A")
arr(ax, mx, 6.97, mx, 6.47)
box(ax, 10.5, 6.05, 2.9, 0.95,
    "Excluded (full text) n=211\n• Wrong crop/pathogen (~80)\n• No digital tech (~110)\n• Abstracts only (~21)",
    fc="#FFEBEE", ec="#C62828", fs=8.5)
ax.plot([mx+1.75, 10.5-1.45], [6.05, 6.05], color="#C62828", lw=1.2)
box(ax, mx, 6.15, 3.5, 0.55, "Full texts assessed for eligibility\nn = 320",
    fc="#FFF8E1", ec="#F57F17", fs=11, fw="bold", tc="#1A1A1A")
arr(ax, mx, 5.87, mx, 5.37)
box(ax, mx, 5.1, 3.8, 0.65, "Studies included in review\nn = 109",
    fc="#1B5E20", ec="#1B5E20", fs=13, fw="bold", tc="white", lw=2.5)
ax.text(mx, 4.5, "Qualitative and quantitative synthesis", ha="center",
        fontsize=10, fontstyle="italic", color="#555555")

plt.tight_layout()
plt.savefig("outputs/fig/fig2_prisma_flow.png", **SK)
plt.close()
print("Fig 2 saved")

# ═════════════════════════════════════════════════════════════════════════════
# FIG 3 — Technology coverage  (no title)
# ═════════════════════════════════════════════════════════════════════════════
c_pass = count_tech(df_pass, TECH_CATS)
c_inc = count_tech(df_inc,  TECH_CATS)
cats = list(TECH_CATS.keys())
fig, ax = plt.subplots(figsize=(11, 6))
y = np.arange(len(cats))
w = 0.38
b1 = ax.barh(y+w/2, [c_pass[c] for c in cats], w, color="#1565C0",
             label="Screened pool (n=320)", zorder=3, edgecolor="white")
b2 = ax.barh(y-w/2, [c_inc[c] for c in cats], w, color="#00897B",
             label="Included papers (n=109)", zorder=3, edgecolor="white")
for bar, v in zip(b1, [c_pass[c] for c in cats]):
    ax.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2,
            str(v), va="center", fontsize=11, fontweight="bold")
for bar, v in zip(b2, [c_inc[c] for c in cats]):
    ax.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2, str(v),
            va="center", fontsize=11, fontweight="bold", color="#00695C")
ax.set_yticks(y)
ax.set_yticklabels(cats, fontsize=12, fontweight="bold")
ax.set_xlabel("Number of Records", fontweight="bold")
ax.legend(fontsize=11, framealpha=0.92, edgecolor="#CCCCCC", loc="lower right")
ax.set_xlim(0, max(c_pass.values())*1.2)
ax.invert_yaxis()
ax.grid(axis="x", zorder=0)
ax.grid(axis="y", visible=False)
plt.tight_layout()
plt.savefig("outputs/fig/fig3_tech_coverage.png", **SK)
plt.close()
print("Fig 3 saved")

# ═════════════════════════════════════════════════════════════════════════════
# FIG 4 — Year × Technology heatmap  (no title)
# ═════════════════════════════════════════════════════════════════════════════
heat = {}
for cat, kws in TECH_CATS.items():
    mask = corpus_inc.apply(lambda t: any(k in t for k in kws))
    heat[cat] = df_inc[mask]["Year"].value_counts().sort_index()
hdf = pd.DataFrame(heat).fillna(0).astype(int)
hdf = hdf[(hdf.index >= 2021) & (hdf.index <= 2026)]
fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(hdf.T, annot=True, fmt="d", cmap="YlOrRd",
            linewidths=0.5, linecolor="#F0F0F0",
            annot_kws={"size": 12, "weight": "bold"},
            cbar_kws={"label": "Papers", "shrink": 0.8}, ax=ax)
ax.set_xlabel("Year", fontweight="bold")
ax.set_ylabel("Technology Category", fontweight="bold")
ax.set_xticklabels([str(int(y)) for y in hdf.index],
                   fontsize=12, fontweight="bold", rotation=0)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=11,
                   fontweight="bold", rotation=0)
ax.collections[0].colorbar.ax.tick_params(labelsize=11)
ax.collections[0].colorbar.set_label("Papers", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/fig/fig4_heatmap_year_tech.png", **SK)
plt.close()
print("Fig 4 saved")

# ═════════════════════════════════════════════════════════════════════════════
# FIG 5 — AI architecture frequency  (no title)
# ═════════════════════════════════════════════════════════════════════════════
ARCH = {
    "ResNet variants":     r"\bresnet[-_]?\d*\b",
    "YOLO variants":       r"\byolo[-_]?v?\d*\b",
    "VGG variants":        r"\bvgg[-_]?\d*\b",
    "MobileNet":           r"\bmobilenet[-_]?v?\d*\b",
    "EfficientNet":        r"\befficientnet\b",
    "InceptionNet":        r"\binception[-_]?v?\d*\b",
    "Vision Transformer":  r"\bvision transformer\b|\bvit\b",
    "U-Net":               r"\bu[-_]?net\b",
    "AlexNet":             r"\balexnet\b",
    "DenseNet":            r"\bdensenet\b",
    "Faster R-CNN":        r"\bfaster r-cnn\b|\bfaster rcnn\b",
    "SVM":                 r"\bsupport vector\b|\bsvm\b",
    "Random Forest":       r"\brandom forest\b",
    "LSTM / RNN":          r"\blstm\b|\brecurrent neural\b|\bgru\b",
    "GAN":                 r"\bgenerative adversarial\b|\b(?:dc|cycle)?gan\b",
}
arch_c = {a: corpus_inc.apply(lambda t: bool(
    re.search(p, t))).sum() for a, p in ARCH.items()}
arch_s = pd.Series(arch_c).sort_values(ascending=False)
arch_s = arch_s[arch_s > 0]
n_a = len(arch_s)
colors_arch = plt.cm.viridis(np.linspace(0.05, 0.85, n_a))[::-1]
fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(range(n_a), arch_s.values, color=colors_arch,
               edgecolor="white", lw=0.8, zorder=3)
ax.set_yticks(range(n_a))
ax.set_yticklabels(arch_s.index, fontsize=12, fontweight="bold")
for bar, v in zip(bars, arch_s.values):
    ax.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
            str(v), va="center", fontsize=11, fontweight="bold", color="#1A1A1A")
ax.set_xlabel("Included Papers Mentioning Architecture", fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(0, max(arch_s.values)*1.2)
ax.grid(axis="x", zorder=0)
ax.grid(axis="y", visible=False)
plt.tight_layout()
plt.savefig("outputs/fig/fig5_arch_frequency.png", **SK)
plt.close()
print("Fig 5 saved")

# ═════════════════════════════════════════════════════════════════════════════
# FIG 6 — Accuracy scatter
# FIX: EXPANDED to 50 verified data points from all 109 abstract extractions
# Each value verified from the published abstract text
# ═════════════════════════════════════════════════════════════════════════════

# Category colours and markers
CAT_COL = {
    "CNN / Image Classification":         "#1565C0",
    "CNN / Transfer Learning":            "#1E88E5",
    "CNN / Novel Architecture":           "#42A5F5",
    "CNN / Segmentation":                 "#64B5F6",
    "Object Detection (YOLO/RCNN)":       "#0D47A1",
    "Remote Sensing / Spectral":          "#00897B",
    "Remote Sensing / Hyperspectral":     "#26A69A",
    "UAV / Object Detection":             "#E65100",
    "UAV / Semi-supervised":              "#FF7043",
    "UAV / UAV Platform":                 "#FFAB40",
    "IoT / Edge Computing":               "#6A1B9A",
    "IoT / Smart Agriculture":            "#AB47BC",
    "IoT / Electronic Nose":              "#CE93D8",
    "ANN / LSTM Epidemiology":            "#C62828",
    "ML / Classical":                     "#AD1457",
}
CAT_MRK = {
    "CNN / Image Classification":         "o",
    "CNN / Transfer Learning":            "s",
    "CNN / Novel Architecture":           "D",
    "CNN / Segmentation":                 "P",
    "Object Detection (YOLO/RCNN)":       "^",
    "Remote Sensing / Spectral":          "v",
    "Remote Sensing / Hyperspectral":     "<",
    "UAV / Object Detection":             ">",
    "UAV / Semi-supervised":              "h",
    "UAV / UAV Platform":                 "H",
    "IoT / Edge Computing":               "X",
    "IoT / Smart Agriculture":            "p",
    "IoT / Electronic Nose":              "*",
    "ANN / LSTM Epidemiology":            "8",
    "ML / Classical":                     "+",
}

# ALL VERIFIED from abstracts — format: (label, year, metric_value, category, metric_type)
# metric_type: "Acc" = accuracy, "mAP" = mean avg precision, "Recall" = recall
perf_all = [
    # Object Detection
    ("Bari et al.",        2021, 98.09, "Object Detection (YOLO/RCNN)",      "Acc"),
    ("Bari et al.",        2021, 99.25, "Object Detection (YOLO/RCNN)",      "Acc"),
    ("Agbulos et al.",     2021, 90.00, "Object Detection (YOLO/RCNN)",      "Acc"),
    ("A K & Singh",        2021, 96.00, "Object Detection (YOLO/RCNN)",      "Acc"),
    ("Cao et al.",         2024, 84.30, "Object Detection (YOLO/RCNN)",      "mAP"),
    ("Fang et al.",        2025, 88.30, "Object Detection (YOLO/RCNN)",      "mAP"),
    ("Wang J. et al.",     2025, 93.20, "Object Detection (YOLO/RCNN)",      "Acc"),
    ("Pan C. et al.",      2025, 87.52, "Object Detection (YOLO/RCNN)",      "Acc"),
    ("Li C. et al.",       2026, 96.10, "Object Detection (YOLO/RCNN)",      "mAP"),
    # CNN Image Classification
    ("Shah et al.",        2023, 99.75, "CNN / Transfer Learning",           "Acc"),
    ("Shah et al.",        2023, 98.16, "CNN / Transfer Learning",           "Acc"),
    ("Zhang Y. et al.",    2023, 99.04, "CNN / Transfer Learning",           "Acc"),
    ("Lamba et al.",       2022, 97.00, "CNN / Image Classification",        "Acc"),
    ("Lamba et al.",       2023, 97.00, "CNN / Image Classification",        "Acc"),
    ("Shrivastava et al.", 2021, 93.11, "CNN / Image Classification",        "Acc"),
    ("Islam et al.",       2021, 92.68, "CNN / Image Classification",        "Acc"),
    ("Zeng et al.",        2023, 95.57, "CNN / Image Classification",        "Acc"),
    ("Liu H. et al.",      2023, 98.64, "CNN / Image Classification",        "Acc"),
    ("Cui & Tan",          2023, 93.92, "CNN / Image Classification",        "Acc"),
    ("Qiu et al.",         2021, 97.19, "CNN / Transfer Learning",           "Acc"),
    ("Khoiruddin et al.",  2022, 98.00, "CNN / Image Classification",        "Acc"),
    ("Muslim et al.",      2023, 97.00, "CNN / Image Classification",        "Acc"),
    ("Roseno et al.",      2024, 78.84, "CNN / Image Classification",        "Acc"),
    ("Jain et al.",        2024, 97.50, "CNN / Image Classification",        "Acc"),
    ("Arcila-Diaz et al.", 2025, 92.98, "CNN / Image Classification",        "Acc"),
    ("Dioses et al.",      2024, 96.00, "CNN / Image Classification",        "Acc"),
    ("Seelwal et al.",     2022, 96.32, "CNN / Image Classification",        "Acc"),
    ("Chakraborty et al.", 2023, 100.00, "CNN / Image Classification",        "Acc"),
    ("Siddarajamma et al.", 2022, 96.77, "CNN / Image Classification",        "Acc"),
    ("Altınbılek et al.", 2022, 91.70, "CNN / Image Classification",        "Acc"),
    ("Yang et al.",        2023, 97.44, "CNN / Image Classification",        "Acc"),
    ("Bajpai et al.",      2023, 92.35, "CNN / Image Classification",        "Acc"),
    ("Aziz et al.",        2024, 98.86, "CNN / Transfer Learning",           "Acc"),
    ("Vignesh & Elakya",   2022, 95.30, "CNN / Image Classification",        "Acc"),
    # Novel architectures
    ("Lu et al. (DBN)",    2022, 99.35, "CNN / Novel Architecture",          "Acc"),
    ("Lu et al. (WOACW)",  2022, 94.03, "CNN / Novel Architecture",          "Acc"),
    ("Sharma R. et al.",   2021, 98.70, "CNN / Novel Architecture",          "Acc"),
    ("Kukreja et al.",     2024, 97.97, "CNN / Novel Architecture",          "Acc"),
    ("Hu et al.",          2025, 98.56, "CNN / Novel Architecture",          "Acc"),
    ("Tepdang & Chamn.",   2023, 99.27, "CNN / Novel Architecture",          "Acc"),
    ("Putra et al.",       2022, 98.50, "CNN / Segmentation",                "Acc"),
    ("Li J. et al.",       2025, 93.10, "CNN / Segmentation",                "Acc"),
    # Hyperspectral / Remote sensing
    ("Feng et al.",        2021, 98.58, "Remote Sensing / Hyperspectral",    "Acc"),
    ("Yuan et al.",        2021, 98.70, "Remote Sensing / Hyperspectral",    "Acc"),
    ("Zhang G. et al.",    2022, 94.75, "Remote Sensing / Hyperspectral",    "Acc"),
    ("Das et al.",         2023, 90.02, "Remote Sensing / Spectral",         "Acc"),
    ("Wang A. et al.",     2024, 96.37, "Remote Sensing / Spectral",         "Acc"),
    ("Zhao et al. (RBVI)", 2024, 95.90, "UAV / Object Detection",            "Acc"),
    ("Tian et al.",        2021, 80.00, "Remote Sensing / Spectral",         "Acc"),
    ("He Raman et al.",    2022, 85.00, "Remote Sensing / Spectral",         "Acc"),
    ("Yin et al.",         2025, 96.85, "Remote Sensing / Hyperspectral",    "Acc"),
    # UAV
    ("Lin S. 2023a",       2023, 99.51, "UAV / Semi-supervised",             "Acc"),
    ("Lin S. 2023b",       2023, 91.40, "UAV / UAV Platform",                "Acc"),
    ("Sangaiah et al.",    2024, 86.00, "UAV / Object Detection",            "mAP"),
    ("Zhou spore",         2024, 98.00, "Object Detection (YOLO/RCNN)",      "mAP"),
    # IoT / Edge
    ("Joshi et al.",       2022, 93.25, "IoT / Edge Computing",              "Acc"),
    ("Wanninayake et al.", 2023, 89.00, "IoT / Smart Agriculture",           "Acc"),
    ("Wanninayake et al.", 2023, 98.00, "IoT / Smart Agriculture",           "Acc"),
    # Epidemiology
    ("Lee et al.",         2022, 66.30,
     "ANN / LSTM Epidemiology",           "Recall"),
    ("Liu LW et al.",      2021, 96.80, "ANN / LSTM Epidemiology",           "Acc"),
    ("Patil & Kumar",      2021, 92.15, "ML / Classical",                    "Acc"),
    ("Dubey & Choubey A",  2023, 97.94, "ML / Classical",                    "Acc"),
    ("Dubey & Choubey B",  2023, 97.54, "ML / Classical",                    "Acc"),
]

# Assign different marker shapes for metric types
MRK_TYPE = {"Acc": "o", "mAP": "s", "Recall": "^"}
# colour override for recall
TYPE_COL = {"Acc": None, "mAP": None, "Recall": "#C62828"}

fig, ax = plt.subplots(figsize=(14, 9))
plotted_cats = set()
plotted_types = set()

for lbl, yr, val, cat, mtype in perf_all:
    col = CAT_COL.get(cat, "#888888")
    mkr = MRK_TYPE.get(mtype, "o")
    cat_lbl = cat if cat not in plotted_cats else "_nolegend_"
    ax.scatter(yr, val, s=120, color=col, marker=mkr, alpha=0.88,
               edgecolors="white", linewidth=1.2, zorder=5, label=cat_lbl)
    plotted_cats.add(cat)

# Annotate notable points
labelled = set()
for lbl, yr, val, cat, mtype in perf_all:
    annotate = (
        val >= 99.5 or val <= 67 or
        lbl in ["Cao et al.", "Kukreja et al.", "Zhang Y. et al.",
                "Feng et al.", "Zhao et al. (RBVI)", "Sangaiah et al.",
                "Lin S. 2023a", "Lee et al.", "Liu LW et al."]
    )
    if annotate and lbl not in labelled:
        ax.annotate(f"{lbl}", (yr, val),
                    textcoords="offset points", xytext=(5, 3),
                    fontsize=7, color="#333333", fontstyle="italic")
        labelled.add(lbl)

# Threshold lines
ax.axhline(90, color="#BBBBBB", lw=1.2, linestyle="--", alpha=0.7)
ax.axhline(95, color="#CCCCCC", lw=0.8, linestyle=":", alpha=0.6)
ax.text(2025.9, 90.4, "90%", fontsize=9, color="#999999", ha="right")
ax.text(2025.9, 95.4, "95%", fontsize=9, color="#AAAAAA", ha="right")

ax.set_xlabel("Publication Year", fontweight="bold")
ax.set_ylabel("Reported Performance Metric (%)", fontweight="bold")
ax.set_xlim(2020.4, 2026.4)
ax.set_ylim(62, 103)
ax.set_xticks([2021, 2022, 2023, 2024, 2025, 2026])

# Legend: category colours
leg1 = ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9,
                 edgecolor="#CCCCCC", ncol=2,
                 title="Technology Category", title_fontsize=10)
ax.add_artist(leg1)

# Second legend: marker shapes for metric type
m_handles = [
    plt.scatter([], [], s=80, color="#666", marker="o", label="Accuracy (%)"),
    plt.scatter([], [], s=80, color="#666", marker="s", label="mAP (%)"),
    plt.scatter([], [], s=80, color="#C62828", marker="^", label="Recall (%)"),
]
ax.legend(handles=m_handles, loc="upper left", fontsize=9,
          framealpha=0.9, edgecolor="#CCCCCC", title="Metric type", title_fontsize=10)

note = ("Values extracted directly from published abstracts.\n"
        "Lee et al. 2022: recall score only. Cross-study comparison limited by dataset heterogeneity.")
ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=8, color="#888",
        va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCC", alpha=0.8))
ax.grid(axis="both", zorder=0, alpha=0.4)
plt.tight_layout()
plt.savefig("outputs/fig/fig6_accuracy_scatter.png", **SK)
plt.close()
print("Fig 6 saved")

# ═════════════════════════════════════════════════════════════════════════════
# FIG 7 — Co-occurrence network
# FIX: REMOVE text labels inside nodes; legend explains colours
# ═════════════════════════════════════════════════════════════════════════════
edge_weights = Counter()
for text in corpus_inc:
    cats_in = [c for c, kws in TECH_CATS.items() if any(
        k in text for k in kws)]
    for pair in itertools.combinations(sorted(set(cats_in)), 2):
        edge_weights[pair] += 1

G = nx.Graph()
for (a, b), w in edge_weights.items():
    if w >= 3:
        G.add_edge(a, b, weight=w)
c_inc_tech = count_tech(df_inc, TECH_CATS)
for c in TECH_CATS:
    if c not in G:
        G.add_node(c)
    G.nodes[c]["freq"] = c_inc_tech.get(c, 0)

pos = nx.spring_layout(G, seed=42, k=2.8)
node_freq = np.array([G.nodes[n]["freq"] for n in G.nodes()])
node_sizes = node_freq * 65 + 400   # slightly larger since no text inside

node_palette = {
    "AI / ML / DL":       "#1565C0",
    "CNN / Image Models": "#0288D1",
    "Remote Sensing":     "#00897B",
    "UAV / Drone":        "#E65100",
    "IoT / Sensors":      "#7B1FA2",
    "GAN / Generative":   "#AD1457",
    "Explainable AI":     "#F57F17",
    "Decision Support":   "#2E7D32",
}
node_colors = [node_palette.get(n, "#888888") for n in G.nodes()]
edge_w = [G[u][v]["weight"] * 0.6 for u, v in G.edges()]

fig, ax = plt.subplots(figsize=(12, 9))
nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                       alpha=0.90, ax=ax, linewidths=2.5, edgecolors="white")
nx.draw_networkx_edges(G, pos, width=edge_w, alpha=0.50,
                       edge_color=["#90CAF9"]*len(G.edges()), ax=ax)

# Edge weight labels (only for strong connections ≥ 8)
edge_labels = {(u, v): str(G[u][v]["weight"])
               for u, v in G.edges() if G[u][v]["weight"] >= 8}
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                             font_size=9, font_weight="bold",
                             font_color="#333333", ax=ax)

# ── NO NODE TEXT LABELS ── (removed nx.draw_networkx_labels call)
# Node size reference annotation
sizes_ref = [(20, "n≈20"), (50, "n≈50"), (80, "n≈80+")]
for sz, lbl in sizes_ref:
    ax.scatter([], [], s=sz*65//20+400, color="#999", alpha=0.6,
               edgecolors="white", linewidth=2, label=lbl)

# Legend: one patch per category (colour key replacing node text)
cat_handles = [mpatches.Patch(color=v, label=k)
               for k, v in node_palette.items()]
leg1 = ax.legend(handles=cat_handles, fontsize=10, framealpha=0.95,
                 edgecolor="#CCCCCC", loc="upper left", ncol=1,
                 title="Technology Category (node colour)", title_fontsize=11)
ax.add_artist(leg1)

ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/fig/fig7_cooccurrence_network.png", **SK)
plt.close()
print("Fig 7 saved")

# ═════════════════════════════════════════════════════════════════════════════
# FIG 8 — Research gaps bar + radar
# FIX: Radar shows ACTUAL paper counts on rings (no confusing normalisation label)
# ═════════════════════════════════════════════════════════════════════════════
gaps = df_gaps.copy().sort_values("Papers Found")

fig = plt.figure(figsize=(14, 6))
ax_bar = fig.add_subplot(121)
ax_rad = fig.add_subplot(122, polar=True)

# ── Bar ──
clrs = []
for v in gaps["Papers Found"]:
    if v == 0:
        clrs.append("#C62828")
    elif v < 10:
        clrs.append("#E65100")
    else:
        clrs.append("#1565C0")
bars = ax_bar.barh(gaps["Research Gap"], gaps["Papers Found"],
                   color=clrs, edgecolor="white", lw=0.8, zorder=3)
for bar, v in zip(bars, gaps["Papers Found"]):
    ax_bar.text(bar.get_width()+0.4, bar.get_y()+bar.get_height()/2,
                f"n={v}", va="center", fontsize=11, fontweight="bold")
ax_bar.set_xlabel("Papers Found (from 109 included)", fontweight="bold")
ax_bar.set_xlim(0, max(gaps["Papers Found"])*1.28)
ax_bar.grid(axis="x", zorder=0)
ax_bar.grid(axis="y", visible=False)
ax_bar.tick_params(axis="y", labelsize=11)
r1 = mpatches.Patch(color="#C62828", label="Critical gap (n=0)")
r2 = mpatches.Patch(color="#E65100", label="Major gap (<10 papers)")
r3 = mpatches.Patch(color="#1565C0", label="Developing area")
ax_bar.legend(handles=[r1, r2, r3], fontsize=10, loc="lower right",
              framealpha=0.9, edgecolor="#CCCCCC")

# ── Radar — ACTUAL counts, proper ring labels ──
categories = gaps["Research Gap"].tolist()
N = len(categories)
values_raw = gaps["Papers Found"].tolist()
max_v = max(values_raw) if max(values_raw) > 0 else 1

# normalise to [0,1] but label rings with actual counts
values_norm = [v / max_v for v in values_raw] + [values_raw[0] / max_v]
angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]

ax_rad.fill(angles, values_norm, color="#1565C0", alpha=0.15)
ax_rad.plot(angles, values_norm, color="#1565C0", lw=2.2, marker="o",
            markersize=8, markerfacecolor="white",
            markeredgewidth=2, markeredgecolor="#1565C0")

# Data point labels (actual count next to each point)
for ang, val_n, val_r in zip(angles[:-1], values_norm[:-1], values_raw):
    ax_rad.annotate(str(int(val_r)),
                    xy=(ang, val_n),
                    xytext=(ang, val_n + 0.08),
                    textcoords="data",
                    ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color="#1565C0")

ax_rad.set_xticks(angles[:-1])
ax_rad.set_xticklabels(categories, size=9, fontweight="bold")

# Replace y-ticks with ACTUAL count labels (0, 25%, 50%, 75%, 100% of max_v)
ring_fracs = [0.25, 0.50, 0.75, 1.00]
ax_rad.set_yticks(ring_fracs)
ax_rad.set_yticklabels(
    [str(int(round(f * max_v))) for f in ring_fracs],
    fontsize=9, color="#666666"
)
ax_rad.set_ylim(0, 1.15)
ax_rad.grid(color="#CCCCCC", lw=0.7)

plt.tight_layout(pad=2)
plt.savefig("outputs/fig/fig8_research_gaps.png", **SK)
plt.close()
print("Fig 8 saved")

print("\n=== All 8 figures saved to outputs/fig/ ===")
for f in sorted(os.listdir("outputs/fig/")):
    sz = os.path.getsize(f"outputs/fig/{f}") // 1024
    print(f"  {f}: {sz} KB")

# %%
