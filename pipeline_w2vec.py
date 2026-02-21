"""
word2vec_pipeline.py
────────────────────
Standalone script version of the Word2Vec project.
Run:  python word2vec_pipeline.py
"""

import os, re, time, warnings, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                          # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import requests
import nltk
warnings.filterwarnings('ignore')

# ── Auto-install missing packages ──────────────────────────────────────────────
def ensure(*pkgs):
    import importlib, subprocess
    for p in pkgs:
        try: importlib.import_module(p.replace('-','_').split('[')[0])
        except ImportError:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', p])

ensure('gensim', 'nltk', 'scikit-learn', 'matplotlib',
       'seaborn', 'pandas', 'numpy', 'requests')

for pkg in ['stopwords', 'punkt', 'punkt_tab']:
    nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, precision_recall_fscore_support)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

STOP_WORDS = set(stopwords.words('english'))
np.random.seed(42)
os.makedirs('models',  exist_ok=True)
os.makedirs('outputs', exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# PART A — Wikipedia API data collection
# ══════════════════════════════════════════════════════════════════════════════
WIKI_SEARCH  = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"

# Wikipedia blocks requests that send no User-Agent header (returns empty body).
# Using a browser-style User-Agent prevents this.
HEADERS = {"User-Agent": "Mozilla/5.0 (Word2Vec-Project/1.0; educational use)"}

def search_titles(query: str, n: int = 10) -> list:
    params = {"action":"query","list":"search","srsearch":query,
              "srlimit":n,"format":"json"}
    try:
        r = requests.get(WIKI_SEARCH, params=params, timeout=10, headers=HEADERS)
        r.raise_for_status()
        return [x['title'] for x in r.json().get('query',{}).get('search',[])]
    except requests.exceptions.JSONDecodeError:
        print(f"  Search error '{query}': empty response (status {r.status_code}) – check User-Agent/firewall")
        return []
    except Exception as e:
        print(f"  Search error '{query}': {e}"); return []

def fetch_summary(title: str):
    try:
        url = WIKI_SUMMARY.format(requests.utils.quote(title.replace(' ','_')))
        r = requests.get(url, timeout=10, headers=HEADERS)
        if r.status_code == 200:
            d = r.json()
            text = d.get('extract','').strip()
            if len(text) > 100:
                return {'title': d.get('title', title), 'text': text}
    except Exception as e:
        print(f"  Fetch error '{title}': {e}")
    return None

CATEGORY_QUERIES = {
    'education':  ['university education','primary school','online learning',
                   'curriculum teaching','higher education policy','e-learning',
                   'school system','educational psychology'],
    'health':     ['public health medicine','hospital healthcare','nutrition diet',
                   'mental health therapy','vaccine immunization','disease prevention',
                   'medical research','epidemiology'],
    'sports':     ['football soccer','basketball sport','olympic games',
                   'tennis championship','cricket sport','swimming athletics',
                   'marathon running','sports training'],
    'technology': ['artificial intelligence','machine learning','computer science',
                   'blockchain technology','cloud computing','robotics automation',
                   'cybersecurity','quantum computing'],
}

TARGET = 30
records = []
for cat, queries in CATEGORY_QUERIES.items():
    print(f"\n[Part A] Category: {cat.upper()}")
    seen, n = set(), 0
    for q in queries:
        if n >= TARGET: break
        for title in search_titles(q):
            if n >= TARGET: break
            if title in seen: continue
            seen.add(title)
            res = fetch_summary(title)
            if res:
                records.append({'title':res['title'],'category':cat,'text':res['text']})
                n += 1
                print(f"  [{n:02d}] {res['title'][:60]}")
            time.sleep(0.15)

if not records:
    print("\n✗ ERROR: No articles were collected.")
    print("  Diagnosis: Wikipedia API returned empty responses.")
    print("  This is a User-Agent issue — now fixed with HEADERS above.")
    print("  If you still see this, verify internet access and try again.")
    sys.exit(1)

df = pd.DataFrame(records)
df.to_csv('wikipedia_corpus.csv', index=False)
print(f"\n✓ Saved wikipedia_corpus.csv  |  Shape: {df.shape}")
print(df['category'].value_counts())

fig, ax = plt.subplots(figsize=(7,4))
df['category'].value_counts().plot(kind='bar', ax=ax,
    color=['#4C72B0','#55A868','#C44E52','#8172B2'], edgecolor='black')
ax.set_title('Article Count per Category', fontsize=14, fontweight='bold')
ax.set_xlabel('Category'); ax.set_ylabel('Count')
plt.xticks(rotation=0); plt.tight_layout()
plt.savefig('outputs/category_distribution.png', dpi=150)
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# PART B — Preprocessing
# ══════════════════════════════════════════════════════════════════════════════
def preprocess(text: str) -> list:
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
    print(f"    BEFORE: {df.iloc[i]['text'][:180]}…")
    print(f"    AFTER : {df.iloc[i]['tokens'][:15]} …")

print(f"\n  Avg tokens/doc: {df['token_count'].mean():.1f}")


# ══════════════════════════════════════════════════════════════════════════════
# PART C — Train Word2Vec
# ══════════════════════════════════════════════════════════════════════════════
sentences  = df['tokens'].tolist()
W2V_PARAMS = dict(vector_size=100, window=5, min_count=2,
                  workers=4, epochs=20, seed=42)

print("\n[Part C] Training CBOW …")
t0 = time.time()
cbow_model = Word2Vec(sentences=sentences, sg=0, **W2V_PARAMS)
ct = time.time() - t0
cbow_model.save('models/cbow_model.model')
print(f"  CBOW done  | vocab={len(cbow_model.wv):,} | time={ct:.2f}s")

print("  Training Skip-gram …")
t0 = time.time()
sg_model = Word2Vec(sentences=sentences, sg=1, **W2V_PARAMS)
st = time.time() - t0
sg_model.save('models/skipgram_model.model')
print(f"  Skip-gram done | vocab={len(sg_model.wv):,} | time={st:.2f}s")

print(f"""
  ┌──────────────────┬────────────┬────────────┐
  │ Metric           │    CBOW    │  Skip-gram │
  ├──────────────────┼────────────┼────────────┤
  │ Training time(s) │ {ct:>10.2f} │ {st:>10.2f} │
  │ Vocab size       │ {len(cbow_model.wv):>10,} │ {len(sg_model.wv):>10,} │
  └──────────────────┴────────────┴────────────┘""")


# ══════════════════════════════════════════════════════════════════════════════
# PART D — Embedding Experiments
# ══════════════════════════════════════════════════════════════════════════════
KEYWORDS = ['teacher','hospital','football','computer','research']
rows = []
print("\n[Part D] Top-10 Similar Words")
for kw in KEYWORDS:
    print(f"\n  Keyword: '{kw}'")
    for name, model in [('CBOW', cbow_model), ('Skip-gram', sg_model)]:
        if kw in model.wv:
            sims = model.wv.most_similar(kw, topn=10)
            top5 = ', '.join(f"{w}({s:.3f})" for w,s in sims[:5])
            print(f"    {name:<12}: {top5}")
            for rank,(w,s) in enumerate(sims,1):
                rows.append({'keyword':kw,'model':name,'rank':rank,'word':w,'score':round(s,4)})
        else:
            print(f"    {name:<12}: '{kw}' not in vocab")

pd.DataFrame(rows).to_csv('outputs/similarity_results.csv', index=False)
print("\n  ✓ Saved outputs/similarity_results.csv")

# Analogies
# pos1 - neg1 + pos2  (word analogy: pos1 is to neg1 as pos2 is to ?)
ANALOGIES = [
    ('student', 'school',    'hospital', 'student - school + hospital'),
    ('teacher', 'education', 'medicine', 'teacher - education + medicine'),
]
print("\n  Analogy Tests")
for pos1, neg1, pos2, desc in ANALOGIES:
    print(f"  {desc}:")
    printed = set()   # guard against duplicate output when vocab partially overlaps
    for name, model in [('CBOW', cbow_model), ('Skip-gram', sg_model)]:
        if name in printed:
            continue
        printed.add(name)
        missing = [w for w in [pos1, neg1, pos2] if w not in model.wv]
        if missing:
            print(f"    {name:<12}: skipped — '{missing[0]}' not in vocabulary")
            continue
        res = model.wv.most_similar(positive=[pos1, pos2], negative=[neg1], topn=3)
        print(f"    {name:<12}: {', '.join(f'{w}({s:.3f})' for w,s in res)}")

# t-SNE + PCA visualisation
CAT_WORDS = {
    'education':  ['school','teacher','student','university','learning',
                   'curriculum','classroom','education','college','study','course','degree'],
    'health':     ['hospital','doctor','medicine','health','patient',
                   'disease','treatment','vaccine','clinical','therapy','medical','nurse'],
    'sports':     ['football','player','team','game','sport',
                   'championship','coach','match','score','tournament','athlete','olympic'],
    'technology': ['computer','software','data','algorithm','network',
                   'digital','system','internet','technology','code','robot','model'],
}
COLOR_MAP = {'education':'#4C72B0','health':'#55A868',
             'sports':'#C44E52','technology':'#8172B2'}

words_50, labels_50 = [], []
for cat, wlist in CAT_WORDS.items():
    c = 0
    for w in wlist:
        if w in sg_model.wv and c < 13:
            words_50.append(w); labels_50.append(cat); c += 1

words_50 = words_50[:50]; labels_50 = labels_50[:50]
vectors   = np.array([sg_model.wv[w] for w in words_50])
colors    = [COLOR_MAP[l] for l in labels_50]

perp = min(15, len(words_50)-1)

# n_iter was renamed to max_iter in scikit-learn 1.4
import sklearn as _sklearn
_skv = tuple(int(x) for x in _sklearn.__version__.split('.')[:2])
_tsne_iter_kwarg = {'max_iter': 1000} if _skv >= (1, 4) else {'n_iter': 1000}

tsne_coords = TSNE(n_components=2, perplexity=perp,
                   random_state=42, **_tsne_iter_kwarg).fit_transform(vectors)
pca_coords  = PCA(n_components=2, random_state=42).fit_transform(vectors)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, coords, title in zip(axes,
    [tsne_coords, pca_coords],
    ['t-SNE (Skip-gram, 50 words)', 'PCA (Skip-gram, 50 words)']):
    ax.scatter(coords[:,0], coords[:,1], c=colors, s=80, alpha=0.8,
               edgecolors='k', lw=0.4)
    for i, word in enumerate(words_50):
        ax.annotate(word, xy=(coords[i,0], coords[i,1]),
                    fontsize=8, ha='right', va='bottom', alpha=0.9)
    handles = [mpatches.Patch(color=c, label=l) for l,c in COLOR_MAP.items()]
    ax.legend(handles=handles, loc='best', fontsize=9)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Component 1'); ax.set_ylabel('Component 2')

plt.tight_layout()
plt.savefig('outputs/embedding_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved outputs/embedding_visualization.png")


# ══════════════════════════════════════════════════════════════════════════════
# PART E — Document Embeddings + Classification
# ══════════════════════════════════════════════════════════════════════════════
def doc_vector(tokens, model):
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)

X_sg   = np.vstack(df['tokens'].apply(lambda t: doc_vector(t, sg_model)))
X_cbow = np.vstack(df['tokens'].apply(lambda t: doc_vector(t, cbow_model)))
y      = df['category'].values

CATEGORIES = sorted(df['category'].unique())
results = {}

print("\n[Part E] Classification")
for name, X in [('Skip-gram', X_sg), ('CBOW', X_cbow)]:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    results[name] = {'y_te': y_te, 'y_pred': y_pred, 'acc': acc}
    print(f"\n  {name}  |  Accuracy: {acc*100:.2f}%")
    print(classification_report(y_te, y_pred, digits=4))

# Confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(res['y_te'], res['y_pred'], labels=CATEGORIES)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CATEGORIES, yticklabels=CATEGORIES, ax=ax,
                linewidths=0.5, linecolor='gray')
    ax.set_title(f'Confusion Matrix – {name} (acc={res["acc"]:.3f})',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# Per-class bar
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, res) in zip(axes, results.items()):
    prec, rec, f1, _ = precision_recall_fscore_support(
        res['y_te'], res['y_pred'], labels=CATEGORIES, zero_division=0)
    x = np.arange(len(CATEGORIES)); w = 0.25
    ax.bar(x-w, prec, w, label='Precision', color='#4C72B0')
    ax.bar(x,   rec,  w, label='Recall',    color='#55A868')
    ax.bar(x+w, f1,   w, label='F1-score',  color='#C44E52')
    ax.set_xticks(x); ax.set_xticklabels(CATEGORIES, rotation=15)
    ax.set_ylim(0, 1.15); ax.legend(fontsize=9)
    ax.set_title(f'{name} – Per-class Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score')

plt.tight_layout()
plt.savefig('outputs/per_class_metrics.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n✓ All outputs saved to outputs/")
print("\n--- Done ---")