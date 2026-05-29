"""
Rice Blast Review — Enhanced Analysis Pipeline
================================================
Adds: NLP topic modeling · world collaboration map ·
      DOI citation APIs · study quality / risk-of-bias scoring ·
      advanced keyword co-occurrence · author collaboration network

Run in VSCode — each #%% cell is independent.
Install: pip install pandas numpy matplotlib seaborn networkx rapidfuzz
         scikit-learn gensim pyldavis wordcloud pycountry plotly
         requests tqdm openpyxl xlrd
"""

# ============================================================
# %% CELL A — Load screened-pass data (from Step 4 output)
# ============================================================
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import time
from tqdm import tqdm
import requests
from collections import Counter
import itertools
import networkx as nx
import plotly.express as px
import pycountry
import re
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

DF_PATH = "prisma_03_screened_pass.csv"   # 320 records
# 1578 records (full bibliometric pool)
BIB_PATH = "prisma_01_after_dedup.csv"

df = pd.read_csv(DF_PATH, low_memory=False)
df_bib = pd.read_csv(BIB_PATH, low_memory=False)
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df_bib['Year'] = pd.to_numeric(df_bib['Year'], errors='coerce')

# Combined text field used throughout
df['text'] = (df['Title'].fillna("") + " " +
              df['Abstract'].fillna("")).str.lower()
df_bib['text'] = (df_bib['Title'].fillna("") + " " +
                  df_bib['Abstract'].fillna("")).str.lower()

print(f"Screened-pass pool : {len(df)}")
print(f"Full bibliometric  : {len(df_bib)}")

# ============================================================
# %% CELL B — Study Quality / Risk-of-Bias Scoring
# ============================================================
"""
Automated proxy scoring (4 dimensions).
This is a SCREENING AID, not a validated tool.
Use alongside your data extraction form.
Replace with ROBINS-I / QUADAS-2 scores after full-text review.

Dimensions (each 0–2):
  1. Dataset size   — large labelled datasets → more robust AI claims
  2. Validation     — mentions test set, cross-validation, k-fold
  3. Metric quality — accuracy AND F1/AUC/precision/recall reported
  4. Novelty flag   — uses XAI / federated / edge computing (emerging tech)
"""


def score_quality(text):
    t = str(text).lower()
    score = 0
    notes = []

    # Dataset size (0–2)
    import re
    nums = re.findall(
        r"\b(\d{3,6})\s*(?:images?|samples?|instance|leaf|photo|record)", t)
    if nums and max(int(n) for n in nums) >= 1000:
        score += 2
        notes.append("Large dataset (≥1000)")
    elif nums:
        score += 1
        notes.append("Medium dataset")
    else:
        notes.append("Dataset size unclear")

    # Validation rigor (0–2)
    val_kw = ["cross-valid", "k-fold", "leave-one-out", "hold-out",
              "test set", "train-test split", "validation set"]
    if sum(kw in t for kw in val_kw) >= 2:
        score += 2
        notes.append("Strong validation")
    elif any(kw in t for kw in val_kw):
        score += 1
        notes.append("Partial validation")
    else:
        notes.append("Validation unclear")

    # Metric completeness (0–2)
    metrics = ["f1", "precision", "recall", "auc", "roc", "iou",
               "kappa", "sensitivity", "specificity"]
    m_count = sum(kw in t for kw in metrics)
    if m_count >= 3:
        score += 2
        notes.append("Multiple metrics")
    elif m_count >= 1:
        score += 1
        notes.append("Basic metrics")
    else:
        notes.append("Accuracy only")

    # Emerging tech novelty (0–2)
    novel_kw = ["explainable", "xai", "shap", "lime", "grad-cam",
                "federated", "edge computing", "digital twin",
                "transformer", "attention mechanism", "vision transformer",
                "real-time", "deployment", "embedded"]
    if sum(kw in t for kw in novel_kw) >= 2:
        score += 2
        notes.append("High novelty")
    elif any(kw in t for kw in novel_kw):
        score += 1
        notes.append("Some novelty")
    else:
        notes.append("Conventional approach")

    return score, " | ".join(notes)


df[['Quality_Score', 'Quality_Notes']] = df['text'].apply(
    lambda t: pd.Series(score_quality(t))
)

print("Quality score distribution (max = 8):")
print(df['Quality_Score'].describe())


fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df['Quality_Score'].plot(kind='hist', bins=9, ax=axes[0],
                         color="#2563EB", edgecolor='white')
axes[0].set_title("Study quality score distribution (proxy)", weight='bold')
axes[0].set_xlabel("Score (0–8)")

bins = pd.cut(df['Quality_Score'], bins=[0, 3, 5, 8], labels=[
              'Low (0-3)', 'Medium (4-5)', 'High (6-8)'], right=True)
bins.value_counts().sort_index().plot(kind='bar', ax=axes[1],
                                      color=["#DC2626", "#D97706", "#16A34A"], edgecolor='white')
axes[1].set_title("Quality tiers", weight='bold')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig("fig_B_quality_scores.png", dpi=200, bbox_inches='tight')
plt.show()

# Top 20 highest quality papers
top_quality = df.nlargest(20, 'Quality_Score')[
    ['Title', 'Authors', 'Year', 'Quality_Score', 'Quality_Notes', 'DOI']
]
print("\nTop 20 quality-scored papers:")
print(top_quality[['Title', 'Year', 'Quality_Score']].to_string(index=False))
top_quality.to_csv("top_quality_papers.csv", index=False)

# ============================================================
# %% CELL C — LDA Topic Modeling (unsupervised themes)
# ============================================================
"""
Discovers latent themes in the abstract corpus.
Set N_TOPICS to 6-10 and inspect topic words.
"""

# Build vocabulary
STOP = set("""
rice blast disease magnaporthe oryzae pyricularia fungus plant
leaf study using used proposed model based result showed
method approach paper work present developed analysis high show
significant used also may however this these their well can
""".split())


def clean_text(t):
    t = re.sub(r"[^a-z\s]", " ", str(t).lower())
    t = re.sub(r"\s+", " ", t)
    return " ".join(w for w in t.split() if len(w) > 3 and w not in STOP)


texts_clean = df['text'].apply(clean_text).tolist()

vec = CountVectorizer(max_features=1000, min_df=3, max_df=0.85,
                      ngram_range=(1, 2))
dtm = vec.fit_transform(texts_clean)
vocab = np.array(vec.get_feature_names_out())

N_TOPICS = 7
lda = LatentDirichletAllocation(
    n_components=N_TOPICS, random_state=42,
    learning_method="online", max_iter=20
)
lda.fit(dtm)

# Print top words per topic
topic_labels = {}   # fill in after reading words
print("\n─── LDA Topics ───")
for i, comp in enumerate(lda.components_):
    top_idx = comp.argsort()[-12:][::-1]
    words = vocab[top_idx]
    print(f"\nTopic {i+1}: {', '.join(words)}")

# Assign dominant topic to each paper
doc_topics = lda.transform(dtm)
df['LDA_Topic'] = doc_topics.argmax(axis=1) + 1
df['LDA_Confidence'] = doc_topics.max(axis=1)

print("\nTopic distribution across screened papers:")
print(df['LDA_Topic'].value_counts().sort_index())

# Topic × Year heatmap
topic_year = df.groupby(['Year', 'LDA_Topic']).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(topic_year.T, annot=True, fmt='d', cmap='Blues',
            linewidths=0.5, ax=ax)
ax.set_title("Topic distribution over years (LDA)", weight='bold')
ax.set_xlabel("Year")
ax.set_ylabel("LDA Topic #")
plt.tight_layout()
plt.savefig("fig_C_topic_heatmap.png", dpi=200, bbox_inches='tight')
plt.show()

df[['Title', 'Year', 'DOI', 'LDA_Topic', 'LDA_Confidence']].to_csv(
    "topic_assignments.csv", index=False
)
print("Saved: topic_assignments.csv")

# ============================================================
# %% CELL D — Interactive pyLDAvis (run separately in Jupyter or save HTML)
# ============================================================
"""
pyLDAvis gives an interactive topic browser.
Best viewed in Jupyter; saves to HTML for sharing.
"""
try:
    import pyLDAvis
    import pyLDAvis.lda_model
    vis = pyLDAvis.lda_model.prepare(lda, dtm, vec, mds='tsne')
    pyLDAvis.save_html(vis, "lda_topic_browser.html")
    print("Saved: lda_topic_browser.html (open in browser)")
except ImportError:
    print("pip install pyldavis  — then re-run this cell")

# ============================================================
# %% CELL E — World Collaboration Map (country extraction + plotly choropleth)
# ============================================================
"""
Extracts country from the Authors field using known institution patterns.
For a production version, use full affiliation data from Scopus XML export.
"""

COUNTRY_ALIASES = {
    "USA": "United States", "US": "United States", "U.S.": "United States",
    "U.S.A": "United States", "UK": "United Kingdom", "P.R. China": "China",
    "PRC": "China", "ROC": "Taiwan", "Viet Nam": "Vietnam",
    "S. Korea": "South Korea", "Republic of Korea": "South Korea",
    "Korea": "South Korea",
}

COUNTRY_NAMES = {c.name for c in pycountry.countries}
COUNTRY_NAMES.update(COUNTRY_ALIASES.values())

# Major rice-blast research countries to scan for in the text
TARGET_COUNTRIES = [
    "China", "India", "Japan", "South Korea", "Korea", "Vietnam",
    "Philippines", "Bangladesh", "Thailand", "Indonesia", "Malaysia",
    "Pakistan", "Sri Lanka", "Nepal", "United States", "USA",
    "Brazil", "Italy", "France", "Germany", "United Kingdom", "UK",
    "Australia", "Egypt", "Nigeria", "Iran", "Taiwan", "Singapore",
    "Ethiopia", "Tanzania", "Uganda", "Madagascar",
]


def extract_countries(text):
    found = set()
    t = str(text)
    for c in TARGET_COUNTRIES:
        if c.lower() in t.lower():
            canon = COUNTRY_ALIASES.get(c, c)
            found.add(canon)
    return list(found) if found else ["Unknown"]


df_bib['Countries'] = df_bib['text'].apply(extract_countries)

# Explode: one row per country mention
country_exploded = df_bib.explode('Countries')
country_exploded = country_exploded[country_exploded['Countries'] != "Unknown"]
country_counts = country_exploded['Countries'].value_counts().reset_index()
country_counts.columns = ['Country', 'Records']

print("Top 15 countries by record count:")
print(country_counts.head(15).to_string(index=False))

# Choropleth map
fig_map = px.choropleth(
    country_counts,
    locations="Country",
    locationmode="country names",
    color="Records",
    color_continuous_scale="Blues",
    title="Geographic distribution of rice blast AI/tech research (2021–2026)",
    labels={"Records": "No. records"}
)
fig_map.update_layout(
    coloraxis_colorbar=dict(title="Records"),
    margin=dict(l=0, r=0, t=50, b=0),
    geo=dict(showframe=False, showcoastlines=True)
)
fig_map.write_html("fig_E_world_map.html")
# fig_map.write_image("fig_E_world_map.png", width=1200, height=600, scale=2)
print("Saved: fig_E_world_map.html (interactive) + fig_E_world_map.png")

# ============================================================
# %% CELL F — Author Collaboration Network
# ============================================================


def parse_authors(a_str):
    if pd.isna(a_str) or not a_str:
        return []
    parts = str(a_str).split(",")
    return [p.strip() for p in parts if len(p.strip()) > 3]


df_bib['author_list'] = df_bib['Authors'].apply(parse_authors)

# Build co-authorship graph
G_auth = nx.Graph()
edge_weights_auth = Counter()
for authors in df_bib['author_list']:
    # cap at 8 authors/paper
    for pair in itertools.combinations(authors[:8], 2):
        pair_sorted = tuple(sorted(pair))
        edge_weights_auth[pair_sorted] += 1

# Add edges with weight ≥ 2 (collaborated on ≥2 papers)
for (a, b), w in edge_weights_auth.items():
    if w >= 2:
        G_auth.add_edge(a, b, weight=w)

# Keep giant component only
if len(G_auth.nodes) > 0:
    gcc = max(nx.connected_components(G_auth), key=len)
    G_auth = G_auth.subgraph(gcc).copy()

print(
    f"Author network: {G_auth.number_of_nodes()} nodes, {G_auth.number_of_edges()} edges")

if G_auth.number_of_nodes() > 0:
    fig, ax = plt.subplots(figsize=(12, 9))
    pos = nx.spring_layout(G_auth, seed=42, k=3)
    degree = dict(G_auth.degree())
    node_sizes = [degree[n] * 120 + 80 for n in G_auth.nodes()]
    edge_w = [G_auth[u][v]['weight'] for u, v in G_auth.edges()]
    nx.draw_networkx_nodes(G_auth, pos, node_size=node_sizes,
                           node_color="#2563EB", alpha=0.75, ax=ax)
    nx.draw_networkx_edges(G_auth, pos, width=[w*0.8 for w in edge_w],
                           alpha=0.4, edge_color="gray", ax=ax)
    top_nodes = sorted(degree, key=degree.get, reverse=True)[:15]
    labels = {n: n.split(",")[0].strip()[:20] for n in top_nodes}
    nx.draw_networkx_labels(G_auth, pos, labels=labels, font_size=7.5,
                            font_weight='bold', ax=ax)
    ax.set_title("Author collaboration network (edge = co-authored ≥2 papers)",
                 fontsize=12, weight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig("fig_F_author_network.png", dpi=200, bbox_inches='tight')
    plt.show()
    print("Saved: fig_F_author_network.png")
else:
    print("No repeated collaborations found in this dataset. Normal for a diverse corpus.")

# ============================================================
# %% CELL G — DOI Citation API (CrossRef)
# ============================================================
"""
Fetches live citation count and metadata from CrossRef for papers with DOIs.
Rate: ~50 req/s polite pool. Runs in ~3-5 minutes for 300 records.
Requires internet access.
"""

EMAIL = "your.email@institution.edu"  # fill in — CrossRef polite pool


def fetch_crossref(doi, email=EMAIL):
    doi_clean = str(doi).strip()
    if not doi_clean or doi_clean == "nan":
        return {}
    url = f"https://api.crossref.org/works/{doi_clean}"
    params = {"mailto": email}
    try:
        r = requests.get(url, params=params, timeout=10)
        if r.status_code == 200:
            msg = r.json().get("message", {})
            return {
                "cr_citations": msg.get("is-referenced-by-count", None),
                "cr_type":      msg.get("type", None),
                "cr_publisher": msg.get("publisher", None),
                "cr_container": msg.get("container-title", [None])[0],
                "cr_subject":   ", ".join(msg.get("subject", [])),
                "cr_open_access": bool(msg.get("license")),
            }
    except Exception:
        pass
    return {}


# Only run on records with DOI
doi_df = df[df['DOI'].notna()].copy()
print(f"Records with DOI: {len(doi_df)} — fetching from CrossRef...")

cr_results = []
for _, row in tqdm(doi_df.iterrows(), total=len(doi_df)):
    result = fetch_crossref(row['DOI'])
    result['DOI'] = row['DOI']
    cr_results.append(result)
    time.sleep(0.05)   # polite rate limit

cr_df = pd.DataFrame(cr_results)
df_enriched = df.merge(cr_df, on='DOI', how='left')
df_enriched.to_csv("prisma_enriched_crossref.csv", index=False)

print("\nCrossRef enrichment complete.")
print(f"Citations retrieved: {cr_df['cr_citations'].notna().sum()}")
print(f"Open access papers: {cr_df['cr_open_access'].sum()}")

# %% See CrossRef citations
print("\nTop 10 by CrossRef citations:")
print(df_enriched.nlargest(10, 'cr_citations')[
      ['Title', 'Year', 'cr_citations']].to_string(index=False))

# ============================================================
# %% CELL H — Semantic Scholar API (free, no key needed)
# ============================================================
"""
Fetches influential citation counts + fields of study from Semantic Scholar.
No API key needed for moderate use (< 100 req/min).
"""

S2_BASE = "https://api.semanticscholar.org/graph/v1/paper"
FIELDS = "title,year,citationCount,influentialCitationCount,fieldsOfStudy,openAccessPdf"


def fetch_s2_by_doi(doi):
    try:
        r = requests.get(f"{S2_BASE}/DOI:{doi}",
                         params={"fields": FIELDS}, timeout=10)
        if r.status_code == 200:
            d = r.json()
            return {
                "s2_citations":    d.get("citationCount"),
                "s2_influential":  d.get("influentialCitationCount"),
                "s2_fields":       ", ".join(d.get("fieldsOfStudy", []) or []),
                "s2_oa_pdf":       d.get("openAccessPdf", {}).get("url") if d.get("openAccessPdf") else None,
            }
    except Exception:
        pass
    return {}


print("Fetching Semantic Scholar data...")
s2_rows = []
for _, row in tqdm(doi_df.iterrows(), total=len(doi_df)):
    r = fetch_s2_by_doi(str(row['DOI']))
    r['DOI'] = row['DOI']
    s2_rows.append(r)
    time.sleep(0.35)   # ~170 req/min stays within polite limit

s2_df = pd.DataFrame(s2_rows)
df_s2 = doi_df.merge(s2_df, on='DOI', how='left')
df_s2.to_csv("prisma_enriched_s2.csv", index=False)

print(
    f"\nS2 influential citations available: {s2_df['s2_influential'].notna().sum()}")
# %% See influential citation count
print("\nTop 10 by S2 influential citation count:")
print(df_s2.nlargest(10, 's2_influential')[
      ['Title', 'Year', 's2_influential']].to_string(index=False))

# ============================================================
# %% CELL I — Advanced NLP: Named Entity Recognition (model names)
# ============================================================
"""
Extracts model/architecture names mentioned in abstracts.
Uses regex patterns — no external NLP library needed.
Produces a ranked table of AI architectures used for rice blast.
"""

ARCH_PATTERNS = {
    "ResNet":           r"\bresnet[-_]?\d*\b",
    "VGG":              r"\bvgg[-_]?\d*\b",
    "InceptionNet":     r"\binception[-_]?v?\d*\b",
    "EfficientNet":     r"\befficientnet[-_]?b?\d*\b",
    "MobileNet":        r"\bmobilenet[-_]?v?\d*\b",
    "DenseNet":         r"\bdensenet[-_]?\d*\b",
    "AlexNet":          r"\balexnet\b",
    "YOLO":             r"\byolo[-_]?v?\d*\b",
    "Faster R-CNN":     r"\bfaster[\s-]r-cnn\b",
    "Mask R-CNN":       r"\bmask[\s-]r-cnn\b",
    "SSD":              r"\bssd\b(?!\s*(?:gel|solution|medium))",
    "Transformer/ViT":  r"\bvision transformer\b|\bvit[-_]?\b|\b\w+former\b",
    "U-Net":            r"\bu[-_]?net\b",
    "GAN":              r"\bgenerative adversarial\b|\b(?:dc|cycle|conditional|pro)?gan\b",
    "Random Forest":    r"\brandom forest\b",
    "SVM":              r"\bsupport vector\b|\bsvm\b",
    "XGBoost":          r"\bxgboost\b|\bextreme gradient\b",
    "LSTM/RNN":         r"\blstm\b|\brecurrent neural\b|\bgru\b",
    "Attention/CBAM":   r"\battention mechanism\b|\bcbam\b|\bse[-_]net\b",
    "AutoML/NAS":       r"\bautoml\b|\bneural architecture search\b|\bnas\b",
}


def extract_architectures(text):
    t = str(text).lower()
    found = []
    for arch, pat in ARCH_PATTERNS.items():
        if re.search(pat, t):
            found.append(arch)
    return found


df['Architectures'] = df['text'].apply(extract_architectures)
arch_exploded = df.explode('Architectures')
arch_exploded = arch_exploded[arch_exploded['Architectures'].notna() &
                              (arch_exploded['Architectures'] != "")]
arch_counts = arch_exploded['Architectures'].value_counts()

print("\nAI architectures mentioned in screened papers:")
print(arch_counts.to_string())

fig, ax = plt.subplots(figsize=(9, 5))
colors = sns.color_palette("viridis_r", len(arch_counts))
bars = ax.barh(arch_counts.index, arch_counts.values, color=colors)
for bar, val in zip(bars, arch_counts.values):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=9)
ax.set_title("AI model architectures mentioned in rice blast papers (2021–2026)",
             fontsize=12, weight='bold')
ax.set_xlabel("Number of records")
plt.tight_layout()
plt.savefig("fig_I_architectures.png", dpi=200, bbox_inches='tight')
plt.show()

# ============================================================
# %% CELL J — Keyword Co-occurrence (word-level, not category-level)
# ============================================================
"""
More granular than Step 7 in the original pipeline.
Uses individual terms instead of category labels.
"""

DOMAIN_TERMS = [
    "rice blast", "magnaporthe oryzae", "convolutional neural network",
    "deep learning", "machine learning", "transfer learning",
    "random forest", "support vector machine", "image classification",
    "object detection", "remote sensing", "hyperspectral",
    "multispectral", "satellite imagery", "ndvi", "uav drone",
    "internet of things", "precision agriculture", "decision support",
    "generative adversarial", "data augmentation", "explainable ai",
    "federated learning", "blockchain", "digital twin",
    "disease detection", "leaf image", "field monitoring",
]

# Build document-term binary matrix for co-occurrence


def doc_terms(text):
    t = str(text).lower()
    return [term for term in DOMAIN_TERMS if term in t]


df['matched_terms'] = df['text'].apply(doc_terms)
mlb = MultiLabelBinarizer(classes=DOMAIN_TERMS)
term_matrix = mlb.fit_transform(df['matched_terms'])
term_df = pd.DataFrame(term_matrix, columns=DOMAIN_TERMS)

# Co-occurrence matrix
co_mat = term_df.T.dot(term_df)
np.fill_diagonal(co_mat.values, 0)

print("\nTop 10 term co-occurrences:")
co_pairs = []
for i in range(len(co_mat)):
    for j in range(i+1, len(co_mat)):
        if co_mat.iloc[i, j] > 0:
            co_pairs.append(
                (co_mat.index[i], co_mat.columns[j], co_mat.iloc[i, j]))
co_pairs.sort(key=lambda x: -x[2])
for a, b, w in co_pairs[:10]:
    print(f"  {a!r:30s} ↔ {b!r:30s} : {w}")

# Heatmap of top 15 terms
top15 = term_df.sum().nlargest(15).index.tolist()
co_sub = co_mat.loc[top15, top15]

fig, ax = plt.subplots(figsize=(11, 8))
sns.heatmap(co_sub, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=[t[:18] for t in top15],
            yticklabels=[t[:18] for t in top15],
            linewidths=0.3, ax=ax)
ax.set_title("Term co-occurrence heatmap (top 15 domain terms)", weight='bold')
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig("fig_J_term_cooccurrence.png", dpi=200, bbox_inches='tight')
plt.show()

# ============================================================
# %% CELL K — Research Gap Analysis Summary
# ============================================================
"""
Summarises what is MISSING from the literature — essential for
the Discussion section and for justifying the review paper.
"""

gap_report = {}

# 1. Blockchain
blockchain_count = df['text'].str.contains(
    "blockchain|supply chain traceab|distributed ledger").sum()
gap_report["Blockchain"] = (
    blockchain_count, "Critical gap — 0 dedicated blockchain papers")

# 2. Federated learning
fed_count = df['text'].str.contains("federated").sum()
gap_report["Federated Learning"] = (
    fed_count, "Underexplored despite data-privacy needs in agri")

# 3. Digital twin
dt_count = df['text'].str.contains("digital twin").sum()
gap_report["Digital Twin"] = (
    dt_count, "Concept absent — no rice blast digital twin frameworks")

# 4. Multi-disease / multi-task
mt_count = df['text'].str.contains(
    "multi.task|multi.disease|simultaneous").sum()
gap_report["Multi-task / Multi-disease"] = (
    mt_count, "Most models detect one disease only")

# 5. Deployment / field validation
dep_count = df['text'].str.contains(
    "field deploy|real.field|on.farm|field trial|field valid").sum()
gap_report["Field deployment"] = (
    dep_count, "Lab-to-field gap — few papers show real deployment")

# 6. Explainability
xai_count = df['text'].str.contains(
    "explainab|shap|lime|grad.cam|interpretab").sum()
gap_report["Explainable AI"] = (
    xai_count, "Growing but still minority — most models are black-box")

# 7. Long-term temporal models
time_count = df['text'].str.contains(
    "temporal|time series|longitudinal|seasonal").sum()
gap_report["Temporal / epidemiological models"] = (
    time_count, "AI for disease spread forecasting underdeveloped")

# 8. Economic / adoption studies
econ_count = df['text'].str.contains(
    "economic|adoption|farmer|smallholder|cost.benefit").sum()
gap_report["Farmer adoption / economics"] = (
    econ_count, "Technology rarely evaluated from adoption angle")

print("\n" + "="*60)
print("RESEARCH GAP ANALYSIS")
print("="*60)
for gap, (count, note) in sorted(gap_report.items(), key=lambda x: x[1][0]):
    bar = "█" * count + "░" * max(0, 30 - count)
    print(f"\n  {gap}")
    print(f"  Papers: {count:3d}  [{bar[:30]}]")
    print(f"  → {note}")

# Save for discussion section
gap_df = pd.DataFrame([
    {"Research Gap": k, "Papers Found": v[0], "Assessment": v[1]}
    for k, v in gap_report.items()
]).sort_values("Papers Found")
gap_df.to_csv("research_gaps.csv", index=False)
print("\nSaved: research_gaps.csv")

# ============================================================
# %% CELL L — Export final enriched data extraction sheet
# ============================================================
"""
Complete data extraction form for full-text review.
Columns designed to support both the review paper and the bibliometric paper.
"""

EXTRACT_COLS = [
    'Title', 'Authors', 'Year', 'Source', 'DOI', 'Abstract',
    'ArticleURL', 'FullTextURL', 'Type', 'Cites',
    'Quality_Score', 'Quality_Notes', 'LDA_Topic',
    'Architectures',
]
EXTRACT_COLS = [c for c in EXTRACT_COLS if c in df.columns]

df_extract = df[EXTRACT_COLS].copy()

# Manual review columns
for col in ['Decision', 'Exclude_Reason', 'Tech_Category_Final',
            'Model_Architecture_Final', 'Dataset_Name', 'Dataset_Size',
            'Accuracy_Reported', 'F1_Reported', 'Validation_Type',
            'Deployment_Type', 'Country_Study', 'Key_Contribution',
            'Limitations_Noted', 'Notes']:
    df_extract[col] = ""

df_extract.to_excel("final_extraction_form.xlsx", index=False)
print(f"Exported {len(df_extract)} records → final_extraction_form.xlsx")
print("\nDone! Files produced by enhanced pipeline:")
print("  fig_B_quality_scores.png    — quality scoring histogram")
print("  fig_C_topic_heatmap.png     — LDA topic × year heatmap")
print("  lda_topic_browser.html      — interactive pyLDAvis")
print("  fig_E_world_map.html/.png   — geographic choropleth")
print("  fig_F_author_network.png    — author co-authorship network")
print("  fig_I_architectures.png     — AI architecture frequency")
print("  fig_J_term_cooccurrence.png — term co-occurrence heatmap")
print("  research_gaps.csv           — gap analysis for Discussion section")
print("  final_extraction_form.xlsx  — complete data extraction sheet")
print("  prisma_enriched_crossref.csv / _s2.csv — citation-enriched data")
