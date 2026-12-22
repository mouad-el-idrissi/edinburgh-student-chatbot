# University Chatbot for Student Services

A local FAQ assistant for University of Edinburgh student services. It answers
questions about registration, exams, fees, documents and support services from a
hand-verified knowledge base — and refuses, rather than guesses, when it has no
grounded answer.

Everything runs on the machine: no API key, no quota, and no student question
leaves the laptop.

*Project 10 — Natural Language Processing, Master Data Science and Engineering
(MSID), Faculté des Sciences de Rabat, Université Mohammed V.*

---

## Results

Leave-one-out over all 475 knowledge patterns: each phrasing is held out in turn,
the method is rebuilt without it, and must recover its intent.

| Method | Accuracy | Macro-F1 | Recall@3 | Latency |
|---|---|---|---|---|
| M1 — rule-based keywords | 0.571 | 0.566 | 0.745 | 1.1 ms |
| M2 — TF-IDF + linear SVM | 0.699 | 0.690 | 0.867 | 44.2 ms |
| **M3 — MiniLM embeddings** | **0.741** | **0.742** | **0.916** | **0.3 ms** |
| M4 — full RAG | 0.741 | 0.742 | 0.916 | 0.3 ms |

M4 shares M3's retriever, so its intent metrics are identical by construction;
what it adds is composing an answer across several topics.

Reproduce with `python scripts/evaluate.py`.

Embeddings were not chosen for accuracy alone — the gain over TF-IDF is modest.
They were chosen because the classifier's confidence could not be used for
routing (its most confident band was its *least* accurate, 33.3%), because
retrieval returns a ranked list rather than a single label, and because it is
~150x faster per query.

---

## How it works

```
question
  -> normalise    shorthand expanded, spelling corrected against the dataset vocabulary
  -> encode       all-MiniLM-L6-v2, 384 dimensions, unit length
  -> retrieve     cosine similarity against 475 patterns, best pattern per intent
  -> route        the top score alone decides
  -> generate     only when needed, bounded by the retrieved passages
  -> verify       every link and email checked against the retrieved text
```

Routing rules, in order:

| Condition | Response |
|---|---|
| greeting score >= 0.70 **and** above the knowledge score | social reply |
| top intent is `out_of_scope`, or score < 0.50 | refuse, suggest, log |
| score >= 0.75 and a single topic | stored answer, verbatim, no model |
| otherwise, or a compound question | RAG: retrieve + Qwen2.5 7B |

A compound question (over fifteen words, or joined by "and" / "also" / "plus",
or carrying more than one question mark) is sent to the model even above 0.75,
because a stored answer would cover only half of it.

### Two models, one runtime

- **all-MiniLM-L6-v2** (Hugging Face, `sentence-transformers`) — an embedding
  model, not an LLM. 22M parameters, encodes a sentence into 384 numbers.
- **Qwen2.5 7B Instruct** (Alibaba), served locally by **Ollama**. It only
  rephrases and combines retrieved answers; it is never asked to recall anything.

The 3B model was tried first and added details absent from the context
("like a doctor's note"); the 7B did not.

---

## Dataset

`data/intents_edinburgh.json` — **38 intents, 543 patterns, 8 categories**,
compiled with AI assistance from official University of Edinburgh pages and then
verified answer by answer against those pages. Verified 2026-12-16.

```json
{
  "tag": "coursework_extension",
  "category": "Assessment Support",
  "patterns":  ["can I get an extension", "I need more time for my essay", ...],
  "responses": ["..."],
  "link": "https://registryservices.ed.ac.uk/...",
  "source": "Applying for support",
  "last_verified": "2026-12-16"
}
```

`patterns` are matched against but never shown. `responses` are shown but never
matched against. That split is what bounds the system: every sentence it can say
was checked by hand.

Two indexes are built from the file: **knowledge** (33 intents, 475 patterns,
including `out_of_scope`) and **conversation** (5 intents, 68 patterns). They are
searched separately so greetings can never compete with real questions.

Patterns must be spelled correctly — the normaliser builds its 922-word
vocabulary from them.

---

## Project structure

```
app.py                      Streamlit interface
requirements.txt
data/
  intents_edinburgh.json    the knowledge base
prompts/
  system_v2.txt             the rules given to the language model
src/
  config.py                 every threshold and model name
  normalize.py              shorthand + spelling correction
  retriever.py              embedding index and semantic search
  pipeline.py               the router
  generator.py              prompt assembly and the Ollama call
  guardrails.py             reference validation
scripts/
  evaluate.py               M1-M4 comparison, leave-one-out
  diagnose.py               threshold sweeps and out-of-scope probes
```

---

## Setup

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on macOS/Linux
pip install -r requirements.txt
ollama pull qwen2.5:7b
```

The first run downloads `all-MiniLM-L6-v2` (~90 MB) from Hugging Face and caches
it. After that the project runs fully offline.

## Running

```bash
streamlit run app.py           # the chat interface, on localhost:8501
```

Command-line entry points, all from the project root:

```bash
python -m src.pipeline         # answer a set of test questions
python -m src.retriever        # show retrieval scores per intent
python -m src.normalize        # show spelling and shorthand corrections
python scripts/evaluate.py     # rebuild the comparison table
python scripts/diagnose.py     # threshold sweeps, out-of-scope probes
```

---

## Design notes

**The guardrail checks references, not facts.** It extracts every URL and email
from a generated answer and rejects the answer if any of them is absent from the
retrieved context, falling back to the stored answer. An invented timescale
carries no link, so it passes — this is a known limit, not an oversight.

**Misspelled patterns were a self-inflicted bug.** Adding typos to `patterns` to
"teach" the retriever put those typos into the normaliser's vocabulary, so the
corrector stopped fixing them. The two strategies are mutually exclusive; the
corrector was kept.

**Excluding `out_of_scope` from the index broke off-topic detection.** "What's
the weather in Edinburgh today" scored 0.673 against accommodation. It has to
compete in the real search, because winning is how it does its job.

---

## Limitations

- No conversational memory: follow-up questions have no context to search.
- The guardrail validates references, not factual claims.
- Severe typos or broad patterns can still misroute a question.
- English only, 38 topics; anything else is refused by design.
- Generation takes roughly 15-25 seconds on CPU.

---

## Authors

Malak Fouad · Mouad El Idrissi · Amina Bakbachi
