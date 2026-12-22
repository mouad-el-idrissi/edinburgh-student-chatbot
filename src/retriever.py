"""Retriever: loads the FAQ dataset, embeds every pattern, and searches by meaning.

Two indexes are built:
  - knowledge: the real intents, including out_of_scope (its patterns are the
    first line of defence against off-topic questions)
  - chitchat:  greetings, thanks, etc. - searched separately so they never
    compete with real questions
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (INTENTS_FILE, EMBEDDING_MODEL, CHITCHAT_CATEGORIES,
                        TOP_K, MARGIN, SPELLFIX)
from src.normalize import Normaliser


def _flatten(intents):
    """[(intent, pattern)] -> (list of pattern strings, array of owner indices)"""
    texts, owner = [], []
    for idx, it in enumerate(intents):
        for p in it["patterns"]:
            texts.append(p)
            owner.append(idx)
    return texts, np.array(owner)


def _best_per_intent(sims, owner):
    """433 pattern scores -> one score per intent (the best pattern wins)."""
    best = {}
    for score, idx in zip(sims, owner):
        if score > best.get(idx, -1.0):
            best[idx] = float(score)
    return best


class Retriever:
    def __init__(self, path=INTENTS_FILE, model_name=EMBEDDING_MODEL):
        with open(path, encoding="utf-8") as f:
            self.intents = json.load(f)["intents"]

        self.by_tag = {it["tag"]: it for it in self.intents}

        self.searchable = [it for it in self.intents
                           if it["category"] not in CHITCHAT_CATEGORIES]
        self.chitchat = [it for it in self.intents
                         if it["category"] in CHITCHAT_CATEGORIES]

        self.texts, self.owner = _flatten(self.searchable)
        self.chat_texts, self.chat_owner = _flatten(self.chitchat)

        self.normaliser = Normaliser(path) if SPELLFIX else None

        print(f"Loading model '{model_name}' (first run downloads it)...")
        self.model = SentenceTransformer(model_name)

        print(f"Encoding {len(self.texts)} knowledge patterns "
              f"+ {len(self.chat_texts)} chitchat patterns...")
        self.vecs = self.model.encode(self.texts, normalize_embeddings=True,
                                      show_progress_bar=True)
        self.chat_vecs = self.model.encode(self.chat_texts,
                                           normalize_embeddings=True)
        print(f"Index ready: {self.vecs.shape[0]} patterns x {self.vecs.shape[1]} dims, "
              f"{len(self.searchable)} searchable intents, "
              f"{len(self.chitchat)} chitchat intents")

    def normalize(self, question):
        """Return (query_used_for_search, [(original, replacement), ...])."""
        if self.normaliser is None:
            return question, []
        return self.normaliser.fix(question)

    def encode(self, question):
        return self.model.encode([question], normalize_embeddings=True)[0]

    def search(self, question, k=TOP_K, margin=MARGIN):
        """Search the knowledge intents. Returns [(intent, score)], best first."""
        best = _best_per_intent(self.vecs @ self.encode(question), self.owner)
        ranked = sorted(best.items(), key=lambda t: -t[1])[:k]
        top = ranked[0][1]
        ranked = [(i, s) for i, s in ranked if s >= top - margin]
        return [(self.searchable[i], s) for i, s in ranked]

    def search_chitchat(self, question):
        """Best greeting / thanks / help match. Returns (intent, score)."""
        best = _best_per_intent(self.chat_vecs @ self.encode(question),
                                self.chat_owner)
        i, s = max(best.items(), key=lambda t: t[1])
        return self.chitchat[i], s


if __name__ == "__main__":          # run with:  python -m src.retriever
    r = Retriever()
    for q in ["When is my exam?",
              "can i get mor time 4 my esay",
              "I was ill and missed my essay deadline, and now I need proof I'm a student for my bank",
              "what's the weather in Edinburgh today",
              "hello there"]:
        print(f'\nQ: "{q}"')
        for intent, score in r.search(q, k=4):
            print(f"   {score:.3f}  {intent['tag']}")
        ci, cs = r.search_chitchat(q)
        print(f"   [chitchat: {cs:.3f} {ci['tag']}]")
