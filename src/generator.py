"""The LLM half of RAG: builds the prompt, calls the model, returns the answer.

The model never adds knowledge. It only rephrases and combines the passages
retrieved from intents_edinburgh.json.

Backend: Ollama, running locally. Free, unlimited, works offline.
"""
from src.config import (PROMPTS, OLLAMA_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
                        SYSTEM_PROMPT_FILE)
from src import guardrails

SYSTEM_PROMPT = (PROMPTS / SYSTEM_PROMPT_FILE).read_text(encoding="utf-8")

# A worked example. Small models follow a demonstration far better than a rule:
# the context says "documentary evidence" and the answer says exactly that,
# with no invented examples and nothing added.
FEW_SHOT = [
    {"role": "user", "content":
     "CONTEXT:\n[1] Students on the scheme must complete the online form and "
     "provide documentary evidence. Late forms are not accepted.\n"
     "    SOURCE: https://example.invalid/scheme\n\n"
     "STUDENT QUESTION: what do I need to do for the scheme?"},
    {"role": "assistant", "content":
     "Complete the online form and provide documentary evidence. Late forms "
     "aren't accepted.\n\nhttps://example.invalid/scheme"},
]


# --------------------------------------------------------------- prompt
def build_user_message(question, hits):
    """CONTEXT block + the question. Entries without a source link are skipped."""
    blocks = []
    for intent, _score in hits:
        if not intent.get("link"):
            continue
        blocks.append(f"[{len(blocks) + 1}] {intent['responses'][0]}\n"
                      f"    SOURCE: {intent['link']}")
    context = "\n\n".join(blocks) if blocks else "(no passages found)"
    return f"CONTEXT:\n{context}\n\nSTUDENT QUESTION: {question}"


def _messages(question, hits, few_shot=True):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        msgs += FEW_SHOT
    msgs.append({"role": "user", "content": build_user_message(question, hits)})
    return msgs


# --------------------------------------------------------------- model call
def stream(question, hits, few_shot=True, model=None):
    """Yield the answer piece by piece. Raises if Ollama is unreachable."""
    import ollama
    chunks = ollama.chat(
        model=model or OLLAMA_MODEL,
        messages=_messages(question, hits, few_shot),
        stream=True,
        options={"temperature": LLM_TEMPERATURE, "num_predict": LLM_MAX_TOKENS},
    )
    for chunk in chunks:
        piece = chunk.get("message", {}).get("content", "")
        if piece:
            yield piece


def generate(question, hits, few_shot=True, model=None):
    """Whole answer as one string (used by evaluate.py and the CLI)."""
    return "".join(stream(question, hits, few_shot, model))


# --------------------------------------------------------------- RAG entry point
def rag_answer(question, hits, few_shot=True, model=None):
    """Called by pipeline.answer(). Falls back to the stored answer on any failure."""
    top_intent, top_score = hits[0]
    sources = [i["link"] for i, _ in hits if i.get("link")]

    try:
        raw = generate(question, hits, few_shot, model)
    except Exception as exc:                      # Ollama not running, model missing
        return {"mode": "llm_error", "text": top_intent["responses"][0],
                "tag": top_intent["tag"], "score": top_score,
                "sources": sources[:1], "error": f"{type(exc).__name__}: {exc}"}

    text = guardrails.strip_meta(raw)
    ok, reason = guardrails.validate(text, hits)
    if not ok:
        return {"mode": "rag_blocked", "text": top_intent["responses"][0],
                "tag": top_intent["tag"], "score": top_score,
                "sources": sources[:1], "reason": reason, "llm_text": text}

    return {"mode": "rag", "text": text, "tag": top_intent["tag"],
            "score": top_score, "sources": sources}


if __name__ == "__main__":          # python -m src.generator
    from src.retriever import Retriever
    r = Retriever()
    q = "I was ill and missed my essay deadline, what are my options?"
    hits = r.search(q)
    print("RETRIEVED:", [(i["tag"], round(s, 3)) for i, s in hits])
    print("\n--- PROMPT SENT ---")
    print(build_user_message(q, hits)[:900], "...\n")
    print("--- ANSWER ---")
    res = rag_answer(q, hits)
    print(f"[{res['mode']}] {res['text']}")
    if res.get("error"):
        print("error:", res["error"])
    if res.get("reason"):
        print("blocked:", res["reason"], "| llm said:", res["llm_text"][:200])
