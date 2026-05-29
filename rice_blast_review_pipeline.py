"""
Rice Blast Digital Technologies Review — Full Pipeline
=======================================================
Paper: "Digital Technologies in Rice Blast Disease Management:
        A Comprehensive Review of AI, IoT, Blockchain, and Emerging Digital Tools"

Workflow:
  Step 1  → Load & inspect all-database export
  Step 2  → Deduplicate (DOI + fuzzy title)
  Step 3  → PRISMA-2020 exclusions (type, year, relevance)
  Step 4  → Abstract-based keyword screening
  Step 5  → Export screened list for manual full-text review
  Step 6  → Bibliometric analysis (trends, journals, keywords)
  Step 7  → Network analysis (keyword co-occurrence)
  Step 8  → Generate PRISMA numbers report
  Step 9  → Technology category tagging
  Step 10 → Export final included set + figures

Usage in VSCode: each #%% cell runs independently with Ctrl+Enter
Install deps: pip install pandas numpy matplotlib seaborn networkx
              rapidfuzz scikit-learn wordcloud openpyxl plotly
"""
# %%
from collections import defaultdict
import itertools
import networkx as nx
import seaborn as sns
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
from rapidfuzz import fuzz, process
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# %% STEP 1 — Load data and inspect
# ============================================================

CSV_PATH = r"0_all_reviews.csv"   # update path if needed
RIS_PATH = r"0_all_reviews.ris"

df = pd.read_csv(CSV_PATH, low_memory=False)

print(f"Total records loaded : {len(df)}")
print(f"Columns              : {df.columns.tolist()}")
print(f"\nYear distribution:\n{df['Year'].value_counts().sort_index()}")
print(f"\nType distribution:\n{df['Type'].value_counts()}")
print(f"\nMissing Abstracts: {df['Abstract'].isna().sum()}")
print(f"Missing DOI       : {df['DOI'].isna().sum()}")
print(f"\nSample titles:")
print(df['Title'].head(10).to_string())

# ============================================================
# %% STEP 2 — Deduplicate (DOI-based first, then fuzzy title)
# ============================================================

df_work = df.copy()
df_work['Title_clean'] = (
    df_work['Title']
    .fillna("")
    .str.lower()
    .str.strip()
    .str.replace(r"[^a-z0-9\s]", "", regex=True)
    .str.replace(r"\s+", " ", regex=True)
)
df_work['DOI_clean'] = df_work['DOI'].fillna("").str.lower().str.strip()

n_before = len(df_work)

# --- Pass 1: exact DOI dedup (keep first occurrence) ---
has_doi = df_work[df_work['DOI_clean'] != ""]
dup_doi = has_doi.duplicated(subset='DOI_clean', keep='first')
doi_dup_idx = has_doi[dup_doi].index
df_work = df_work.drop(index=doi_dup_idx)
print(f"After DOI dedup: {len(df_work)} records  (removed {len(doi_dup_idx)})")

# --- Pass 2: fuzzy title dedup (threshold 92) ---
# Only needed for records without DOI; adjust threshold to taste
titles = df_work['Title_clean'].tolist()
indices = df_work.index.tolist()
to_drop = set()

print("Running fuzzy title deduplication (may take ~30-90 s)...")
for i, (idx, title) in enumerate(zip(indices, titles)):
    if idx in to_drop or not title:
        continue
    # compare against remaining titles after position i
    for j in range(i + 1, len(titles)):
        jdx = indices[j]
        if jdx in to_drop:
            continue
        score = fuzz.token_sort_ratio(title, titles[j])
        if score >= 92:
            to_drop.add(jdx)   # keep earlier occurrence

df_work = df_work.drop(index=list(to_drop))
n_after_dedup = len(df_work)
print(
    f"After fuzzy-title dedup: {n_after_dedup} records (removed {len(to_drop)})")
print(f"\nTotal duplicates removed: {n_before - n_after_dedup}")

# Save intermediate
df_work.to_csv("prisma_01_after_dedup.csv", index=False)

# ============================================================
# %% STEP 3 — PRISMA exclusion #1: type & year filter
# ============================================================

# Keep only peer-reviewed types
KEEP_TYPES = {
    "JournalArticle", "Journal Article", "Article",
    "Review", "Conference", "Conference Paper", "Book Chapter"
}

df_s = df_work.copy()
df_s['Type_norm'] = df_s['Type'].fillna("Unknown")

before = len(df_s)
df_s = df_s[df_s['Type_norm'].isin(KEEP_TYPES)]
print(
    f"After type filter  : {len(df_s)} (removed {before - len(df_s)} HTML/PDF/citation rows)")

# Year filter (2021-2026)
before = len(df_s)
df_s['Year'] = pd.to_numeric(df_s['Year'], errors='coerce')
df_s = df_s[df_s['Year'].between(2021, 2026)]
print(
    f"After year filter  : {len(df_s)} (removed {before - len(df_s)} out-of-range)")

df_s.to_csv("prisma_02_after_type_year.csv", index=False)

# ============================================================
# %% STEP 4 — PRISMA exclusion #2: Abstract-keyword screening
# ============================================================
"""
Inclusion criteria:
  - Mentions rice blast / Magnaporthe oryzae / Pyricularia oryzae
  - AND mentions ≥1 digital technology keyword
Exclusion:
  - General rice disease (not blast)
  - Chemical/fungicide only papers (no digital tech)
  - No abstract AND no title hit
"""

BLAST_KW = [
    "rice blast", "blast disease", "magnaporthe oryzae",
    "pyricularia oryzae", "blast fungus", "m. oryzae", "p. oryzae",
    "neck blast", "panicle blast", "leaf blast"
]

TECH_KW = [
    "artificial intelligence", "machine learning", "deep learning",
    "convolutional neural network", "cnn", "transfer learning",
    "random forest", "support vector machine", "svm",
    "neural network", "yolo", "resnet", "vgg", "inception",
    "iot", "internet of things", "sensor", "wireless sensor",
    "blockchain", "smart contract", "distributed ledger",
    "uav", "drone", "unmanned aerial", "aerial image",
    "remote sensing", "satellite", "hyperspectral", "multispectral",
    "ndvi", "spectral", "lidar",
    "decision support", "precision agriculture",
    "image classification", "object detection",
    "plant disease detection", "disease diagnosis",
    "generative adversarial", "gan", "federated learning",
    "explainable ai", "xai", "digital twin",
    "mobile app", "smartphone", "edge computing", "cloud computing",
    "data augmentation", "semantic segmentation"
]


def has_any(text, keywords):
    """Return True if any keyword appears in text (case-insensitive)."""
    t = str(text).lower()
    return any(kw in t for kw in keywords)


def screen_record(row):
    combined = f"{row.get('Title', '')} {row.get('Abstract', '')}"
    return has_any(combined, BLAST_KW) and has_any(combined, TECH_KW)


df_s['screen_pass'] = df_s.apply(screen_record, axis=1)
df_pass = df_s[df_s['screen_pass']].copy()
df_fail = df_s[~df_s['screen_pass']].copy()

print(f"Passed screening  : {len(df_pass)}")
print(f"Failed screening  : {len(df_fail)}")

# Flag records with missing abstracts that passed on title only
df_pass['abstract_missing'] = df_pass['Abstract'].isna()
print(
    f"  → Of which, abstract missing (title-only pass): {df_pass['abstract_missing'].sum()}")

df_pass.to_csv("prisma_03_screened_pass.csv", index=False)
df_fail.to_csv("prisma_03_screened_fail.csv", index=False)

# ============================================================
# %% STEP 5 — Export for manual full-text review (Excel)
# ============================================================
"""
This sheet goes to you (or co-authors) for the full-text inclusion decision.
Columns: Title, Authors, Year, Source, DOI, Abstract, ArticleURL, Decision, Exclude_Reason
"""

cols_export = [
    'Title', 'Authors', 'Year', 'Source', 'DOI',
    'Abstract', 'ArticleURL', 'FullTextURL', 'Type', 'Cites'
]
cols_export = [c for c in cols_export if c in df_pass.columns]

df_export = df_pass[cols_export].copy()
df_export['Decision'] = ""   # Reviewer fills: Include / Exclude
df_export['Exclude_Reason'] = ""   # If excluded: reason
# AI / IoT / Blockchain / UAV / Remote Sensing / DSS / Other
df_export['Tech_Category'] = ""
df_export['Notes'] = ""

df_export.to_excel("prisma_04_fulltext_review_sheet.xlsx", index=False)
print(
    f"Exported {len(df_export)} records for full-text review → prisma_04_fulltext_review_sheet.xlsx")

# ============================================================
# %% STEP 6 — Bibliometric analysis (full pre-screened pool)
# ============================================================
"""
Bibliometric analysis uses the FULL deduplicated pool (n after dedup)
not just the PRISMA-filtered set. This is standard practice.
Reference: Aria & Cuccurullo (2017), bibliometrix package approach.
"""


sns.set_theme(style="whitegrid", palette="muted")

df_bib = pd.read_csv("prisma_01_after_dedup.csv", low_memory=False)
df_bib['Year'] = pd.to_numeric(df_bib['Year'], errors='coerce')

# --- 6a. Publication trend by year ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

year_counts = df_bib['Year'].value_counts().sort_index()
axes[0].bar(year_counts.index.astype(int), year_counts.values,
            color=sns.color_palette("Blues_d", len(year_counts)))
axes[0].set_title("Publication trend (2021–2026)", fontsize=13, weight='bold')
axes[0].set_xlabel("Year")
axes[0].set_ylabel("Number of records")
for x, y in zip(year_counts.index.astype(int), year_counts.values):
    axes[0].text(x, y + 5, str(y), ha='center', fontsize=9)

# Cumulative
axes[1].plot(year_counts.index.astype(int), year_counts.cumsum().values,
             marker='o', linewidth=2.5, color="#2563EB")
axes[1].fill_between(year_counts.index.astype(
    int), year_counts.cumsum().values, alpha=0.15)
axes[1].set_title("Cumulative publications", fontsize=13, weight='bold')
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Cumulative records")

plt.tight_layout()
plt.savefig("fig_01_publication_trend.png", dpi=200, bbox_inches='tight')
plt.show()
print("Saved: fig_01_publication_trend.png")

# ============================================================
# %% STEP 6b — Top journals / sources
# ============================================================

top_journals = (
    df_bib['Source']
    .dropna()
    .value_counts()
    .head(20)
)

fig, ax = plt.subplots(figsize=(10, 7))
sns.barplot(y=top_journals.index, x=top_journals.values,
            palette="Blues_r", ax=ax)
ax.set_title("Top 20 publication sources", fontsize=13, weight='bold')
ax.set_xlabel("Number of records")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig("fig_02_top_journals.png", dpi=200, bbox_inches='tight')
plt.show()
print("Saved: fig_02_top_journals.png")

# ============================================================
# %% STEP 6c — Top cited papers
# ============================================================

df_bib['Cites'] = pd.to_numeric(df_bib['Cites'], errors='coerce')
top_cited = df_bib.nlargest(20, 'Cites')[
    ['Title', 'Authors', 'Year', 'Source', 'Cites', 'DOI']]
print("\nTop 20 cited papers:")
print(top_cited.to_string(index=False))
top_cited.to_csv("top_cited_papers.csv", index=False)

# ============================================================
# %% STEP 6d — Technology keyword frequency in abstracts
# ============================================================

TECH_CATEGORIES = {
    "AI / ML / DL": [
        "machine learning", "deep learning", "artificial intelligence",
        "neural network", "random forest", "support vector", "naive bayes",
        "gradient boost", "xgboost", "logistic regression"
    ],
    "CNN / Image Models": [
        "convolutional neural network", "cnn", "yolo", "resnet", "vgg",
        "inception", "alexnet", "efficientnet", "mobilenet", "densenet",
        "transfer learning", "image classif", "object detection"
    ],
    "Remote Sensing": [
        "remote sensing", "satellite", "hyperspectral", "multispectral",
        "ndvi", "spectral imaging", "sentinel", "landsat", "lidar"
    ],
    "UAV / Drone": [
        "uav", "drone", "unmanned aerial", "aerial image",
        "aerial survey", "aerial photograph"
    ],
    "IoT / Sensors": [
        "iot", "internet of things", "sensor", "wireless sensor",
        "smart sensor", "edge computing", "embedded system",
        "microcontroller", "raspberry", "arduino"
    ],
    "Blockchain": [
        "blockchain", "smart contract", "distributed ledger",
        "ethereum", "hyperledger", "traceability"
    ],
    "Decision Support": [
        "decision support", "dss", "expert system", "precision agriculture",
        "management system", "mobile app", "smartphone app"
    ],
    "GAN / Generative": [
        "generative adversarial", "gan", "data augmentation",
        "synthetic image", "image generation"
    ],
    "Explainable AI": [
        "explainable ai", "xai", "shap", "lime", "interpretab",
        "grad-cam", "gradcam", "attention map"
    ],
}


def count_tech_in_corpus(df_in, categories):
    counts = {}
    corpus = (df_in['Abstract'].fillna("") + " " +
              df_in['Title'].fillna("")).str.lower()
    for cat, kws in categories.items():
        mask = corpus.apply(lambda t: any(kw in t for kw in kws))
        counts[cat] = mask.sum()
    return pd.Series(counts).sort_values(ascending=False)


tech_freq = count_tech_in_corpus(df_bib, TECH_CATEGORIES)
print("\nTechnology frequency in corpus:")
print(tech_freq.to_string())

fig, ax = plt.subplots(figsize=(9, 5))
colors = sns.color_palette("viridis", len(tech_freq))
bars = ax.barh(tech_freq.index, tech_freq.values, color=colors)
ax.set_title("Technology coverage across all records",
             fontsize=13, weight='bold')
ax.set_xlabel("Number of records")
for bar, val in zip(bars, tech_freq.values):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=9)
plt.tight_layout()
plt.savefig("fig_03_tech_frequency.png", dpi=200, bbox_inches='tight')
plt.show()
print("Saved: fig_03_tech_frequency.png")

# ============================================================
# %% STEP 7 — Keyword co-occurrence network
# ============================================================
"""
Build a keyword co-occurrence graph from title/abstract text.
Nodes = technology terms. Edge weight = co-occurrence count.
"""


# Flatten: all tech keywords with their category label
all_kw_flat = {kw: cat for cat, kws in TECH_CATEGORIES.items() for kw in kws}

corpus = (df_bib['Abstract'].fillna("") + " " +
          df_bib['Title'].fillna("")).str.lower()

# For co-occurrence, use one representative keyword per category per document


def doc_categories(text, categories):
    found = []
    for cat, kws in categories.items():
        if any(kw in text for kw in kws):
            found.append(cat)
    return found


edge_weights = defaultdict(int)
for text in corpus:
    cats_in_doc = doc_categories(text, TECH_CATEGORIES)
    for pair in itertools.combinations(sorted(set(cats_in_doc)), 2):
        edge_weights[pair] += 1

G = nx.Graph()
for (a, b), w in edge_weights.items():
    if w >= 5:   # minimum co-occurrence threshold
        G.add_edge(a, b, weight=w)

# Add node sizes from tech_freq
for node in G.nodes():
    G.nodes[node]['freq'] = tech_freq.get(node, 0)

# Layout and draw
fig, ax = plt.subplots(figsize=(11, 8))
pos = nx.spring_layout(G, seed=42, k=2.5)

node_sizes = [G.nodes[n]['freq'] * 8 + 200 for n in G.nodes()]
edge_widths = [G[u][v]['weight'] / 15 for u, v in G.edges()]

cmap = plt.cm.get_cmap('tab10')
colors_node = [cmap(i) for i in range(len(G.nodes()))]

nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                       node_color=colors_node, alpha=0.85, ax=ax)
nx.draw_networkx_edges(G, pos, width=edge_widths,
                       alpha=0.5, edge_color='gray', ax=ax)
nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold', ax=ax)

edge_labels = {(u, v): f"{d['weight']}" for u, v,
               d in G.edges(data=True) if d['weight'] >= 20}
nx.draw_networkx_edge_labels(
    G, pos, edge_labels=edge_labels, font_size=7, ax=ax)

ax.set_title("Technology co-occurrence network (node size = frequency, edge = co-occurrence)",
             fontsize=12, weight='bold')
ax.axis('off')
plt.tight_layout()
plt.savefig("fig_04_cooccurrence_network.png", dpi=200, bbox_inches='tight')
plt.show()
print("Saved: fig_04_cooccurrence_network.png")

# ============================================================
# %% STEP 8 — Generate PRISMA numbers report
# ============================================================


def prisma_report(n_identified, n_after_dedup, n_after_type_year, n_screened, n_fulltext, n_included):
    print("=" * 55)
    print("PRISMA 2020 Flow — Counts for your paper")
    print("=" * 55)
    print(f"Identification")
    print(f"  Records identified (all databases) : {n_identified}")
    print(f"  PubMed                             : 15")
    print(f"  Google Scholar                     : 920")
    print(f"  Scopus                             : 121")
    print(f"  Semantic Scholar                   : 1,000")
    print()
    print(f"Screening")
    print(
        f"  After duplicate removal            : {n_after_dedup}  (removed {n_identified - n_after_dedup})")
    print(
        f"  After type/year filter             : {n_after_type_year}  (removed {n_after_dedup - n_after_type_year})")
    print(
        f"  After title/abstract screening     : {n_screened}  (removed {n_after_type_year - n_screened})")
    print()
    print(f"Eligibility")
    print(f"  Full texts sought                  : {n_screened}")
    print(f"  Full texts assessed                : {n_fulltext}")
    print()
    print(f"Included")
    print(f"  Studies included in review         : {n_included}")
    print("=" * 55)


# Fill in your actual numbers after manual full-text review
prisma_report(
    n_identified=2056,
    n_after_dedup=len(df_bib),           # exact from Step 2
    n_after_type_year=len(df_s),          # exact from Step 3
    n_screened=len(df_pass),          # exact from Step 4
    n_fulltext=len(df_pass),          # same (update after retrieval)
    n_included=0                      # fill after manual review
)

# ============================================================
# %% STEP 9 — Tag technology categories (for included papers)
# ============================================================
"""
Run this after you fill in the Decision column in the Excel sheet.
Load the reviewed file and tag each included paper by tech category.
"""

# Uncomment and run after manual review is complete:
df_reviewed = pd.read_excel("prisma_04_fulltext_review_REVIEWED.xlsx")
df_included = df_reviewed[df_reviewed['Decision'].str.strip(
).str.lower() == 'include'].copy()

# Auto-tag if Tech_Category column is empty
corpus_inc = (df_included['Abstract'].fillna("") +
              " " + df_included['Title'].fillna("")).str.lower()


def auto_tag(text):
    tags = []
    for cat, kws in TECH_CATEGORIES.items():
        if any(kw in text for kw in kws):
            tags.append(cat)
    return " | ".join(tags) if tags else "Other"


df_included['Auto_Tech_Tags'] = corpus_inc.apply(auto_tag)
df_included.to_excel("prisma_05_included_final.xlsx", index=False)
print(f"Final included set: {len(df_included)} papers")
print(df_included['Auto_Tech_Tags'].value_counts())

# ============================================================
# %% STEP 10 — Year × Technology heatmap (for included papers)
# ============================================================
"""
After Step 9 is complete, run this to generate the
year-by-technology heatmap for the review paper.
"""

# Example using screened pass set as proxy (replace with df_included later)
df_heat = df_pass.copy()
corpus_h = (df_heat['Abstract'].fillna("") + " " +
            df_heat['Title'].fillna("")).str.lower()

heat_data = {}
for cat, kws in TECH_CATEGORIES.items():
    mask = corpus_h.apply(lambda t: any(kw in t for kw in kws))
    sub = df_heat[mask]
    heat_data[cat] = sub['Year'].value_counts().sort_index()

heatdf = pd.DataFrame(heat_data).fillna(0).astype(int)
# heatdf = heatdf[heatdf.index.between(2021, 2026)]
heatdf = heatdf[(heatdf.index >= 2021) & (heatdf.index <= 2026)]

fig, ax = plt.subplots(figsize=(11, 5))
sns.heatmap(heatdf.T, annot=True, fmt='d', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'No. papers'})
ax.set_title("Publications per technology category per year",
             fontsize=13, weight='bold')
ax.set_xlabel("Year")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig("fig_05_year_tech_heatmap.png", dpi=200, bbox_inches='tight')
plt.show()
print("Saved: fig_05_year_tech_heatmap.png")

print("\n✓ Pipeline complete. Next: open prisma_04_fulltext_review_sheet.xlsx")
print("  and fill the 'Decision' and 'Exclude_Reason' columns for each record.")

# %%
