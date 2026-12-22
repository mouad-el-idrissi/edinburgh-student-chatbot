"""Measures how well scores separate correct from incorrect matches,
so the HIGH / LOW thresholds in config.py can be set from evidence.

Run from the project root:   python -m scripts.diagnose
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import INTENTS_FILE, EMBEDDING_MODEL, CHITCHAT_CATEGORIES

OOS_TESTS = [
    "what's the weather in Edinburgh today",
    "tell me a joke about students",
    "who won the football last night",
    "what is the capital of Morocco",
    "recommend a good restaurant near campus",
    "can you write my dissertation for me",
    "how do I cook pasta",
    "what time is it",
]

def main():
    intents = json.load(open(INTENTS_FILE, encoding="utf-8"))["intents"]
    searchable = [it for it in intents if it["category"] not in CHITCHAT_CATEGORIES]

    texts, owner = [], []
    for i, it in enumerate(searchable):
        for p in it["patterns"]:
            texts.append(p)
            owner.append(i)
    owner = np.array(owner)

    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"Encoding {len(texts)} patterns from {len(searchable)} intents...")
    V = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    # ---- leave-one-out: every pattern must be matched by its siblings ----
    S = V @ V.T
    np.fill_diagonal(S, -1.0)              # never match yourself

    tops, correct = [], []
    for r in range(len(texts)):
        best = {}
        for s, o in zip(S[r], owner):
            if s > best.get(o, -1.0):
                best[o] = s
        o_best, s_best = max(best.items(), key=lambda t: t[1])
        tops.append(s_best)
        correct.append(o_best == owner[r])
    tops, correct = np.array(tops), np.array(correct)

    print("\n== SCORE vs CORRECTNESS (leave-one-out) ==")
    print(f"{'score band':<14}{'queries':>9}{'share':>8}{'top-1 correct':>15}")
    for lo, hi in [(0,.35),(.35,.45),(.45,.55),(.55,.65),(.65,.75),(.75,1.01)]:
        m = (tops >= lo) & (tops < hi)
        if m.sum():
            print(f"{lo:.2f}-{hi:.2f}     {m.sum():>9}{m.mean()*100:>7.1f}%{correct[m].mean()*100:>14.1f}%")
    print(f"\noverall top-1 accuracy: {correct.mean()*100:.1f}%")
    print(f"correct matches   mean {tops[correct].mean():.3f}")
    print(f"incorrect matches mean {tops[~correct].mean():.3f}")

    # ---- out-of-scope behaviour ----
    print("\n== OUT-OF-SCOPE QUESTIONS ==")
    oos_tops = []
    for q in OOS_TESTS:
        sims = V @ model.encode([q], normalize_embeddings=True)[0]
        best = {}
        for s, o in zip(sims, owner):
            if s > best.get(o, -1.0):
                best[o] = s
        o_best, s_best = max(best.items(), key=lambda t: t[1])
        oos_tops.append(s_best)
        flag = "OK (out_of_scope)" if searchable[o_best]["tag"] == "out_of_scope" else "MISSED"
        print(f"  {s_best:.3f}  {searchable[o_best]['tag']:<26} {flag}  <- {q}")
    oos_tops = np.array(oos_tops)

    # ---- threshold sweep ----
    print("\n== THRESHOLD SWEEP ==")
    print(f"{'LOW':>6}{'real Qs kept':>15}{'of those correct':>19}{'OOS refused':>14}")
    for th in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        kept = tops >= th
        oos_ref = (oos_tops < th).mean() * 100
        acc = correct[kept].mean()*100 if kept.sum() else 0
        print(f"{th:>6.2f}{kept.mean()*100:>14.1f}%{acc:>18.1f}%{oos_ref:>13.1f}%")

    print("\n== HIGH sweep (how often we skip the LLM, and how safe that is) ==")
    print(f"{'HIGH':>6}{'skip LLM':>12}{'of those correct':>19}")
    for th in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        hi = tops >= th
        acc = correct[hi].mean()*100 if hi.sum() else 0
        print(f"{th:>6.2f}{hi.mean()*100:>11.1f}%{acc:>18.1f}%")

if __name__ == "__main__":
    main()
