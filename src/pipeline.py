"""The router: decides how each question is answered.

    chitchat match          -> canned conversational reply
    top tag is out_of_scope -> refuse + log
    score < LOW             -> refuse + log
    score >= HIGH           -> verified JSON answer, no LLM
    otherwise               -> RAG (the LLM writes from the retrieved context)

route()  is used by the app, so it can stream the LLM output.
answer() is the blocking version, used by evaluate.py and the CLI.
"""
import csv
import random
from datetime import datetime

from src.config import HIGH, LOW, CHITCHAT_HIGH, LOG_FILE

FALLBACK = ("I don't have that information. Please contact EdHelp: "
            "https://edhelp.ed.ac.uk")

MULTI_HINTS = (" and ", " also ", " plus ", " as well as ")


def is_multi_part(question):
    """Cheap test for a compound question - worth sending to the LLM even when
    one topic matches strongly, because a canned answer would cover only half."""
    q = question.lower()
    return (len(q.split()) > 15
            or any(h in q for h in MULTI_HINTS)
            or q.count("?") > 1)


def log_unanswered(question, score):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "question", "top_score"])
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    question, f"{score:.3f}"])


def _direct(intent, score, mode):
    return {"mode": mode,
            "text": random.choice(intent["responses"]),
            "tag": intent["tag"],
            "score": score,
            "sources": [intent["link"]] if intent.get("link") else []}


def route(question, retriever, use_llm=False):
    """Decide what to do.

    Returns (decision, payload):
        ("answer", result_dict)  -> show it as is
        ("rag",    hits)         -> caller runs the LLM over these passages
    """
    query, corrections = retriever.normalize(question)
    hits = retriever.search(query)
    top_intent, top_score = hits[0]

    # 1. conversational, and clearly better than the knowledge match
    chit_intent, chit_score = retriever.search_chitchat(query)
    if chit_score >= CHITCHAT_HIGH and chit_score > top_score:
        return "answer", dict(_direct(chit_intent, chit_score, "chitchat"),
                              corrections=corrections)

    # 2. off topic (out_of_scope won the search)
    if top_intent["tag"] == "out_of_scope":
        log_unanswered(question, top_score)
        return "answer", {"mode": "out_of_scope", "text": FALLBACK,
                          "tag": "out_of_scope", "score": top_score,
                          "sources": [],
                          "suggestions": [i for i, _ in hits[1:]],
                          "corrections": corrections}

    # 3. nothing matched well enough to trust
    if top_score < LOW:
        log_unanswered(question, top_score)
        return "answer", {"mode": "fallback", "text": FALLBACK, "tag": None,
                          "score": top_score, "sources": [],
                          "suggestions": [i for i, _ in hits],
                          "corrections": corrections}

    # 4. confident single match -> straight from the dataset
    if top_score >= HIGH and not is_multi_part(question):
        return "answer", dict(_direct(top_intent, top_score, "direct"),
                              corrections=corrections)

    # 5. ambiguous or compound -> the LLM's job
    if use_llm:
        return "rag", hits
    return "answer", dict(_direct(top_intent, top_score, "would_rag"),
                          corrections=corrections)


def answer(question, retriever, use_llm=False, **llm_kwargs):
    """Blocking version: returns a finished result dict."""
    decision, payload = route(question, retriever, use_llm)
    if decision == "answer":
        return payload
    from src import generator
    return generator.rag_answer(question, payload, **llm_kwargs)


if __name__ == "__main__":          # python -m src.pipeline
    from src.retriever import Retriever
    r = Retriever()
    for q in ["hello", "thanks a lot", "When is my exam?", "how do I get a transcript",
              "I was ill and missed my essay deadline, and now I need proof I'm a student for my bank",
              "can i get mor time 4 my esay", "what's the weather in Edinburgh today",
              "how do I cook pasta", "qwertyuiop asdfgh"]:
        res = answer(q, r)
        print(f'\nQ: "{q}"')
        print(f"   [{res['mode']}] {res['tag']} ({res['score']:.3f})")
        print(f"   {res['text'][:140]}{'...' if len(res['text']) > 140 else ''}")
