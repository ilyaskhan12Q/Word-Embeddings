"""
w2vec.py  —  Word2Vec Pipeline
===============================
Parts A-E: Load CSV → Preprocess → Train CBOW & Skip-gram →
           Embedding experiments → Logistic Regression classifier

Usage:
    python w2vec.py

Make sure wikipedia_corpus.csv is in the same folder.
To re-collect the CSV via Wikipedia API, see the commented scraper at the bottom.
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import re
import sys
import time
import warnings

warnings.filterwarnings('ignore')

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')           # non-interactive backend (saves to file)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import nltk
import sklearn

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from gensim.models import Word2Vec

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── NLTK data ─────────────────────────────────────────────────────────────────
for _pkg in ['stopwords', 'punkt', 'punkt_tab']:
    nltk.download(_pkg, quiet=True)

# ── Global settings ───────────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words('english'))
np.random.seed(42)
os.makedirs('models',  exist_ok=True)
os.makedirs('outputs', exist_ok=True)


# ==============================================================================
# PART A — Load Dataset
# ==============================================================================
# Scraping is disabled — using the existing CSV file.
# To re-collect data via Wikipedia API, see the scraper section at the bottom
# of this file.

CSV_PATH = 'wikipedia_corpus.csv'

if not os.path.exists(CSV_PATH):
    print(f"ERROR: '{CSV_PATH}' not found.")
    print("Place wikipedia_corpus.csv in the same folder as this script,")
    print("or uncomment the scraper section at the bottom to re-collect it.")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)
print(f"[Part A] Loaded '{CSV_PATH}'  |  Shape: {df.shape}")
print(df['category'].value_counts())

fig, ax = plt.subplots(figsize=(7, 4))
df['category'].value_counts().plot(
    kind='bar', ax=ax,
    color=['#4C72B0', '#55A868', '#C44E52', '#8172B2'],
    edgecolor='black'
)
ax.set_title('Article Count per Category', fontsize=14, fontweight='bold')
ax.set_xlabel('Category')
ax.set_ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('outputs/category_distribution.png', dpi=150)
plt.close()
print("  Saved outputs/category_distribution.png")


# ==============================================================================
# PART B — Preprocessing
# ==============================================================================
def preprocess(text):
    """Lowercase -> remove punctuation -> tokenize -> remove stopwords -> len>=2."""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    return [t for t in tokens if t not in STOP_WORDS and len(t) >= 2]


df['tokens'] = df['text'].apply(preprocess)
df['token_count'] = df['tokens'].apply(len)

print("\n[Part B] Before / After Preprocessing Examples")
for i in range(3):
    print(f"\n  [{i+1}] {df.iloc[i]['category']} | {df.iloc[i]['title']}")
    print(f"    BEFORE: {df.iloc[i]['text'][:180]}...")
    print(f"    AFTER : {df.iloc[i]['tokens'][:15]} ...")

print(f"\n  Avg tokens/doc : {df['token_count'].mean():.1f}")
print(f"  Min / Max tokens: {df['token_count'].min()} / {df['token_count'].max()}")


# ==============================================================================
# PART C — Train Word2Vec (CBOW and Skip-gram)
# ==============================================================================
sentences = df['tokens'].tolist()

# Shared base params
BASE_PARAMS = dict(vector_size=100, workers=4, seed=42)

# CBOW: wider window + more epochs compensates for context averaging.
# min_count=1 keeps all words on a small corpus (~120 docs).
CBOW_PARAMS = dict(
    sg=0, window=7, min_count=1, epochs=40,
    negative=10, alpha=0.025, min_alpha=0.0001
)

# Skip-gram: narrower window is fine; learns rare words better.
SG_PARAMS = dict(
    sg=1, window=5, min_count=2, epochs=20,
    negative=10, alpha=0.025, min_alpha=0.0001
)

print("\n[Part C] Training CBOW ...")
t0 = time.time()
cbow_model = Word2Vec(sentences=sentences, **BASE_PARAMS, **CBOW_PARAMS)
cbow_time = time.time() - t0
cbow_model.save('models/cbow_model.model')
print(f"  CBOW done     | vocab={len(cbow_model.wv):,} | time={cbow_time:.2f}s")

print("  Training Skip-gram ...")
t0 = time.time()
sg_model = Word2Vec(sentences=sentences, **BASE_PARAMS, **SG_PARAMS)
sg_time = time.time() - t0
sg_model.save('models/skipgram_model.model')
print(f"  Skip-gram done | vocab={len(sg_model.wv):,} | time={sg_time:.2f}s")

print(f"""
  Training Summary
  ┌──────────────────┬────────────┬────────────┐
  │ Metric           │    CBOW    │  Skip-gram │
  ├──────────────────┼────────────┼────────────┤
  │ Training time(s) │ {cbow_time:>10.2f} │ {sg_time:>10.2f} │
  │ Vocab size       │ {len(cbow_model.wv):>10,} │ {len(sg_model.wv):>10,} │
  │ Vector size      │        100 │        100 │
  │ Window           │          7 │          5 │
  └──────────────────┴────────────┴────────────┘""")


# ==============================================================================
# PART D — Embedding Experiments
# ==============================================================================

# ── D1: Top-10 most similar words for 5 keywords ─────────────────────────────
KEYWORDS = ['teacher', 'hospital', 'football', 'computer', 'research']
sim_rows = []

print("\n[Part D] Top-10 Similar Words")
for kw in KEYWORDS:
    print(f"\n  Keyword: '{kw}'")
    for name, model in [('CBOW', cbow_model), ('Skip-gram', sg_model)]:
        if kw in model.wv:
            sims = model.wv.most_similar(kw, topn=10)
            top5 = ', '.join(f"{w}({s:.3f})" for w, s in sims[:5])
            print(f"    {name:<12}: {top5}")
            for rank, (w, s) in enumerate(sims, 1):
                sim_rows.append({
                    'keyword': kw, 'model': name,
                    'rank': rank, 'word': w, 'score': round(s, 4)
                })
        else:
            print(f"    {name:<12}: '{kw}' not in vocab")

pd.DataFrame(sim_rows).to_csv('outputs/similarity_results.csv', index=False)
print("\n  Saved outputs/similarity_results.csv")

# ── D2: Analogy tests ─────────────────────────────────────────────────────────
# Formula: pos1 - neg1 + pos2  =>  result
ANALOGIES = [
    ('student', 'school',    'hospital', 'student - school + hospital'),
    ('teacher', 'education', 'medicine', 'teacher - education + medicine'),
]

print("\n  Analogy Tests")
for pos1, neg1, pos2, desc in ANALOGIES:
    print(f"  {desc}:")
    for name, model in [('CBOW', cbow_model), ('Skip-gram', sg_model)]:
        missing = [w for w in [pos1, neg1, pos2] if w not in model.wv]
        if missing:
            print(f"    {name:<12}: skipped — '{missing[0]}' not in vocabulary")
            continue
        result = model.wv.most_similar(
            positive=[pos1, pos2], negative=[neg1], topn=3
        )
        print(f"    {name:<12}: {', '.join(f'{w}({s:.3f})' for w,s in result)}")

# ── D3: t-SNE + PCA visualisation (50 words) ─────────────────────────────────
CAT_WORDS = {
    'education':  ['school', 'teacher', 'student', 'university', 'learning',
                   'curriculum', 'classroom', 'education', 'college', 'study',
                   'course', 'degree'],
    'health':     ['hospital', 'doctor', 'medicine', 'health', 'patient',
                   'disease', 'treatment', 'vaccine', 'clinical', 'therapy',
                   'medical', 'nurse'],
    'sports':     ['football', 'player', 'team', 'game', 'sport',
                   'championship', 'coach', 'match', 'score', 'tournament',
                   'athlete', 'olympic'],
    'technology': ['computer', 'software', 'data', 'algorithm', 'network',
                   'digital', 'system', 'internet', 'technology', 'code',
                   'robot', 'model'],
}
COLOR_MAP = {
    'education':  '#4C72B0',
    'health':     '#55A868',
    'sports':     '#C44E52',
    'technology': '#8172B2',
}

words_50, labels_50 = [], []
for cat, wlist in CAT_WORDS.items():
    count = 0
    for w in wlist:
        if w in sg_model.wv and count < 13:
            words_50.append(w)
            labels_50.append(cat)
            count += 1

words_50  = words_50[:50]
labels_50 = labels_50[:50]
vectors   = np.array([sg_model.wv[w] for w in words_50])
colors    = [COLOR_MAP[l] for l in labels_50]

# TSNE: 'n_iter' renamed to 'max_iter' in scikit-learn 1.4
_skv = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
_tsne_kwarg = {'max_iter': 1000} if _skv >= (1, 4) else {'n_iter': 1000}

perp        = min(15, len(words_50) - 1)
tsne_coords = TSNE(n_components=2, perplexity=perp,
                   random_state=42, **_tsne_kwarg).fit_transform(vectors)
pca_coords  = PCA(n_components=2, random_state=42).fit_transform(vectors)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
plot_titles = ['t-SNE (Skip-gram, 50 words)', 'PCA (Skip-gram, 50 words)']

for ax, coords, plot_title in zip(axes, [tsne_coords, pca_coords], plot_titles):
    ax.scatter(coords[:, 0], coords[:, 1],
               c=colors, s=80, alpha=0.8, edgecolors='k', lw=0.4)
    for i, word in enumerate(words_50):
        ax.annotate(word, xy=(coords[i, 0], coords[i, 1]),
                    fontsize=8, ha='right', va='bottom', alpha=0.9)
    handles = [mpatches.Patch(color=c, label=l) for l, c in COLOR_MAP.items()]
    ax.legend(handles=handles, loc='best', fontsize=9)
    ax.set_title(plot_title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Component 1')
    ax.set_ylabel('Component 2')

plt.tight_layout()
plt.savefig('outputs/embedding_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved outputs/embedding_visualization.png")


# ==============================================================================
# PART E — Document Embeddings + Classification
# ==============================================================================
def doc_vector(tokens, model):
    """Average word vectors for all tokens present in the model vocabulary."""
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)


X_sg   = np.vstack(df['tokens'].apply(lambda t: doc_vector(t, sg_model)))
X_cbow = np.vstack(df['tokens'].apply(lambda t: doc_vector(t, cbow_model)))
y      = df['category'].values

CATEGORIES = sorted(df['category'].unique())
results    = {}

print("\n[Part E] Classification")
for name, X in [('Skip-gram', X_sg), ('CBOW', X_cbow)]:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    # StandardScaler normalises embedding magnitudes — critical for CBOW
    # lbfgs handles multiclass natively (multi_class arg removed in sklearn 1.6)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    LogisticRegression(
                       max_iter=2000, random_state=42,
                       C=0.5, solver='lbfgs'
                   ))
    ])
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)
    results[name] = {'y_te': y_te, 'y_pred': y_pred, 'acc': acc}

    print(f"\n  {name}  |  Accuracy: {acc*100:.2f}%")
    print(classification_report(y_te, y_pred,
                                digits=4, target_names=CATEGORIES))

# ── Confusion matrix heatmaps ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(res['y_te'], res['y_pred'], labels=CATEGORIES)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CATEGORIES, yticklabels=CATEGORIES,
                ax=ax, linewidths=0.5, linecolor='gray')
    ax.set_title(f'Confusion Matrix — {name}  (acc={res["acc"]:.3f})',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Per-class precision / recall / F1 bar chart ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, res) in zip(axes, results.items()):
    prec, rec, f1, _ = precision_recall_fscore_support(
        res['y_te'], res['y_pred'], labels=CATEGORIES, zero_division=0
    )
    x = np.arange(len(CATEGORIES))
    w = 0.25
    ax.bar(x - w, prec, w, label='Precision', color='#4C72B0')
    ax.bar(x,     rec,  w, label='Recall',    color='#55A868')
    ax.bar(x + w, f1,   w, label='F1-score',  color='#C44E52')
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORIES, rotation=15)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.set_title(f'{name} — Per-class Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score')

plt.tight_layout()
plt.savefig('outputs/per_class_metrics.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nAll outputs saved to outputs/")
print("Models saved to models/")
print("\n--- Done ---")


# ==============================================================================
# SCRAPER (disabled — uncomment to re-collect wikipedia_corpus.csv)
# ==============================================================================
# import requests
#
# WIKI_SEARCH  = "https://en.wikipedia.org/w/api.php"
# WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"
# HEADERS = {"User-Agent": "Mozilla/5.0 (Word2Vec-Project/1.0; educational use)"}
#
# def search_titles(query, n=10):
#     params = {"action": "query", "list": "search",
#               "srsearch": query, "srlimit": n, "format": "json"}
#     try:
#         r = requests.get(WIKI_SEARCH, params=params,
#                          timeout=10, headers=HEADERS)
#         r.raise_for_status()
#         return [x['title'] for x in r.json().get('query',{}).get('search',[])]
#     except Exception as e:
#         print(f"  Search error '{query}': {e}")
#         return []
#
# def fetch_summary(title):
#     try:
#         url = WIKI_SUMMARY.format(
#             requests.utils.quote(title.replace(' ', '_'))
#         )
#         r = requests.get(url, timeout=10, headers=HEADERS)
#         if r.status_code == 200:
#             d = r.json()
#             text = d.get('extract', '').strip()
#             if len(text) > 100:
#                 return {'title': d.get('title', title), 'text': text}
#     except Exception as e:
#         print(f"  Fetch error '{title}': {e}")
#     return None
#
# CATEGORY_QUERIES = {
#     'education':  ['university education', 'primary school', 'online learning',
#                    'curriculum teaching', 'higher education policy', 'e-learning',
#                    'school system', 'educational psychology'],
#     'health':     ['public health medicine', 'hospital healthcare', 'nutrition diet',
#                    'mental health therapy', 'vaccine immunization', 'disease prevention',
#                    'medical research', 'epidemiology'],
#     'sports':     ['football soccer', 'basketball sport', 'olympic games',
#                    'tennis championship', 'cricket sport', 'swimming athletics',
#                    'marathon running', 'sports training'],
#     'technology': ['artificial intelligence', 'machine learning', 'computer science',
#                    'blockchain technology', 'cloud computing', 'robotics automation',
#                    'cybersecurity', 'quantum computing'],
# }
#
# TARGET  = 30
# records = []
# for cat, queries in CATEGORY_QUERIES.items():
#     print(f"\n[Scraper] Category: {cat.upper()}")
#     seen, n = set(), 0
#     for q in queries:
#         if n >= TARGET:
#             break
#         for title in search_titles(q):
#             if n >= TARGET:
#                 break
#             if title in seen:
#                 continue
#             seen.add(title)
#             res = fetch_summary(title)
#             if res:
#                 records.append({
#                     'title':    res['title'],
#                     'category': cat,
#                     'text':     res['text']
#                 })
#                 n += 1
#                 print(f"  [{n:02d}] {res['title'][:60]}")
#             time.sleep(0.15)
#
# if not records:
#     print("ERROR: No articles collected. Check internet connection.")
#     sys.exit(1)
#
# pd.DataFrame(records).to_csv('wikipedia_corpus.csv', index=False)
# print("Saved wikipedia_corpus.csv")