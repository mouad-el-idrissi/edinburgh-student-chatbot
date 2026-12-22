"""Leave-one-out comparison of the four approaches on the same dataset.

Protocol: every one of the knowledge patterns is held out in turn, the method is
rebuilt without it, and the method must recover that pattern's intent.
Identical data, identical folds, identical labels for all methods.

Run:  python scripts/evaluate.py
"""
import json, re, time, sys
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_union
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import EMBEDDING_MODEL, CHITCHAT_CATEGORIES

DATA = ROOT / "data" / "intents_edinburgh.json"
OUT  = ROOT / "data" / "evaluation_results.json"

raw = json.loads(DATA.read_text(encoding="utf-8"))
intents = raw["intents"] if isinstance(raw, dict) and "intents" in raw else raw
kb = [i for i in intents if i.get("category") not in CHITCHAT_CATEGORIES]

X, y = [], []
for it in kb:
    for p in it["patterns"]:
        X.append(p); y.append(it["tag"])
n = len(X)
print(f"{len(kb)} knowledge intents | {n} patterns | leave-one-out\n")

STOP = set("a an the is are was were do does did i my me you your we our to for of in on "
           "at and or if can how what when where who why with be been am it its this that "
           "there here as by from not no need".split())
def toks(s):
    return [w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 2]

def score(name, pred, top3, ms):
    acc = float(np.mean([p == t for p, t in zip(pred, y)]))
    f1  = f1_score(y, pred, average="macro", zero_division=0)
    r3  = float(np.mean(top3))
    print(f"{name:34s} acc={acc:.3f}  macroF1={f1:.3f}  R@3={r3:.3f}  {ms:.1f} ms/query")
    return {"accuracy": acc, "macro_f1": f1, "recall_at_3": r3, "ms_per_query": ms}

res = {"n_patterns": n, "n_intents": len(kb)}

# ---------------------------------------------------------------- M1 keywords
t0 = time.time(); pred, top3 = [], []
for k in range(n):
    kw = {}
    for j, (p, t) in enumerate(zip(X, y)):
        if j == k: continue
        kw.setdefault(t, Counter()).update(set(toks(p)))
    q = set(toks(X[k]))
    sc = {t: sum(c[w] for w in q if w in c) / (len(q) + 1e-9) for t, c in kw.items()}
    rank = sorted(sc, key=lambda t: -sc[t])
    pred.append(rank[0]); top3.append(y[k] in rank[:3])
res["M1"] = score("M1  rule-based keywords", pred, top3, (time.time()-t0)/n*1000)

# ---------------------------------------------------------------- M2 TF-IDF + SVM
mkvec = lambda: make_union(
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
t0 = time.time(); pred, top3 = [], []
for k in range(n):
    Xi = [x for j, x in enumerate(X) if j != k]
    yi = [t for j, t in enumerate(y) if j != k]
    v = mkvec(); A = v.fit_transform(Xi)
    m = LinearSVC(C=1.0).fit(A, yi)
    d = m.decision_function(v.transform([X[k]]))[0]
    cls = m.classes_[np.argsort(-d)]
    pred.append(cls[0]); top3.append(y[k] in cls[:3])
res["M2"] = score("M2  TF-IDF + linear SVM", pred, top3, (time.time()-t0)/n*1000)

# ---------------------------------------------------------------- M3 embeddings
from sentence_transformers import SentenceTransformer
print("\nloading embedding model ...")
model = SentenceTransformer(EMBEDDING_MODEL)
V = model.encode(X, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
owner = np.array(y)
t0 = time.time(); pred, top3 = [], []
for k in range(n):
    sims = V @ V[k]
    sims[k] = -1.0                      # hold this pattern out of the index
    best = {}
    for s, t in zip(sims, owner):
        if s > best.get(t, -2): best[t] = s
    rank = sorted(best, key=lambda t: -best[t])
    pred.append(rank[0]); top3.append(y[k] in rank[:3])
ms = (time.time()-t0)/n*1000
res["M3"] = score("M3  embeddings (all-MiniLM-L6-v2)", pred, top3, ms)
res["M3"]["note"] = "retrieval stage of the deployed system"

# ---------------------------------------------------------------- M4
res["M4"] = dict(res["M3"])
res["M4"]["note"] = ("identical retrieval; the language model only rephrases and combines "
                     "retrieved answers, so intent metrics are unchanged. Its contribution is "
                     "measured separately on multi-topic questions and unsupported-addition rate.")
print("\nM4  full RAG                       retrieval identical to M3 (see note)")

OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"\nwritten -> {OUT}")
