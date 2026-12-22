"""Streamlit interface for the Edinburgh student services chatbot.

Run from the project root:   streamlit run app.py
"""
import streamlit as st

from src.retriever import Retriever
from src import pipeline, generator, guardrails
from src.config import ROOT, OLLAMA_MODEL

ASSETS = ROOT / "assets"
CUSTOM_LOGO = ASSETS / "logo.png"          # drop your own file here to override
MARK = CUSTOM_LOGO if CUSTOM_LOGO.exists() else ASSETS / "avatar.png"
BOT_AVATAR = str(MARK) if MARK.exists() else "🎓"

st.set_page_config(page_title="Edinburgh Student Services",
                   page_icon=str(MARK) if MARK.exists() else "🎓",
                   layout="centered")

st.markdown("""
<style>
  /* ============================= canvas ============================= */
  .stApp {
    background:
      radial-gradient(900px 480px at 14% -8%,  rgba(59,130,246,.16), transparent 62%),
      radial-gradient(760px 420px at 92% 4%,   rgba(37,99,235,.11),  transparent 60%),
      #0A0C10;
  }
  .block-container { padding-top: 2.6rem; padding-bottom: 6rem; max-width: 760px; }

  html, body, [class*="st-"], .stMarkdown, button, input, textarea {
    font-family: -apple-system, "Segoe UI", Inter, Roboto, system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  /* icons use ligature fonts - never override those, or the glyph names leak */
  [data-testid="stIconMaterial"], .material-symbols-rounded,
  span[class^="material-"], span[class*=" material-"], .material-icons {
    font-family: "Material Symbols Rounded", "Material Icons" !important;
  }

  /* ============================= masthead ============================= */
  .pill {
    display:inline-flex; align-items:center; gap:.5rem;
    border:1px solid rgba(59,130,246,.32); border-radius:999px;
    padding:.34rem .85rem; margin-bottom:1.5rem;
    font-size:.72rem; font-weight:600; letter-spacing:.055em; text-transform:uppercase;
    color:#9FC2FF; background:rgba(59,130,246,.07);
  }
  .pill i { width:6px; height:6px; border-radius:50%; background:#3B82F6;
            box-shadow:0 0 9px 2px rgba(59,130,246,.75); display:inline-block; }

  .mast h1 {
    font-size: 2.85rem; font-weight: 800; letter-spacing: -.035em;
    line-height: 1.06; margin: 0 0 1.15rem; color: #F2F5FA;
  }
  .mast h1 em {
    font-style: normal; display: block; color: #4D9CFF;
    text-shadow: 0 0 38px rgba(59,130,246,.42);
  }
  .mast p {
    font-size: .97rem; line-height: 1.6; color: #93A0B8; margin: 0 0 1.9rem;
    max-width: 34rem; letter-spacing: -.004em;
  }
  .mast p b { color: #CBD6E8; font-weight: 600; }

  /* ============================= messages ============================= */
  .stChatMessage { background: transparent !important; border: 0 !important;
                   padding: .1rem 0 1.2rem !important; }
  .stChatMessage p { font-size: .95rem; line-height: 1.66; color:#DCE3EF;
                     letter-spacing:-.004em; }
  .stChatMessage a { color:#6FA8FF; text-decoration:none;
                     border-bottom:1px solid rgba(111,168,255,.3); }

  .meta { font-size:.7rem; color:#6B7689; margin-top:.6rem;
          letter-spacing:.012em; font-variant-numeric:tabular-nums; }
  .meta b { color:#9AA7BC; font-weight:600; }
  .dot { display:inline-block; width:5px; height:5px; border-radius:50%;
         margin-right:.45rem; vertical-align:.08em; }

  /* ============================= buttons ============================= */
  div[data-testid="stButton"] > button {
    background:#12161E; border:1px solid rgba(120,140,180,.17); color:#B8C4D8;
    border-radius:13px; padding:.78rem .95rem; font-size:.855rem; font-weight:500;
    letter-spacing:-.004em; text-align:left; line-height:1.4;
    transition: all .17s cubic-bezier(.4,0,.2,1);
  }
  div[data-testid="stButton"] > button:hover {
    border-color:rgba(59,130,246,.55); background:#151B26; color:#EAF1FF;
    transform: translateY(-1px);
    box-shadow:0 5px 20px -6px rgba(59,130,246,.3);
  }
  div[data-testid="stButton"] > button:focus { box-shadow:none; color:#EAF1FF; }

  /* ============================= input ============================= */
  div[data-testid="stChatInput"] {
    border-radius:15px; border:1px solid rgba(120,140,180,.19);
    background:#11151D;
  }
  div[data-testid="stChatInput"]:focus-within {
    border-color:rgba(59,130,246,.55);
    box-shadow:0 0 0 3px rgba(59,130,246,.11);
  }

  /* ============================= sidebar ============================= */
  section[data-testid="stSidebar"] { border-right:1px solid rgba(120,140,180,.1); }
  section[data-testid="stSidebar"] .block-container { padding-top:2.4rem; }
  section[data-testid="stSidebar"] hr { margin:1.15rem 0; border-color:rgba(120,140,180,.13); }

  .streamlit-expanderHeader { font-size:.78rem; color:#6B7689; }

  /* ============================= sidebar blocks ============================= */
  .sb-title { font-size:.98rem; font-weight:700; color:#E8EEF9; letter-spacing:-.015em;
              margin:.55rem 0 .15rem; }
  .sb-sub   { font-size:.71rem; color:#6B7689; line-height:1.45; margin-bottom:.2rem; }
  .sb-h     { font-size:.67rem; font-weight:700; letter-spacing:.09em;
              text-transform:uppercase; color:#5E6A7E; margin:0 0 .5rem; }
  .kb       { display:flex; gap:.4rem; margin-bottom:.1rem; }
  .kb div   { flex:1; text-align:center; padding:.45rem .2rem; border-radius:9px;
              background:rgba(59,130,246,.07); border:1px solid rgba(59,130,246,.16); }
  .kb b     { display:block; font-size:.92rem; color:#9FC2FF; line-height:1.3; }
  .kb span  { font-size:.6rem; text-transform:uppercase; letter-spacing:.06em;
              color:#5E6A7E; }
  .steps    { font-size:.73rem; color:#8794A8; line-height:1.72; margin:0; padding:0;
              list-style:none; }
  .steps li { padding-left:1.15rem; position:relative; }
  .steps li:before { content:""; position:absolute; left:0; top:.52em; width:5px;
                     height:5px; border-radius:50%; background:#3B82F6; opacity:.75; }
  .proj { border:1px solid rgba(120,140,180,.16); border-radius:11px;
          padding:.65rem .75rem; background:rgba(120,140,180,.045); }
  .proj b { display:block; font-size:.72rem; color:#AAB7CC; margin-bottom:.22rem;
            font-weight:600; }
  .proj p { font-size:.68rem; color:#636E80; line-height:1.55; margin:0; }
  .foot { margin-top:3.4rem; font-size:.68rem; color:#4E5767; line-height:1.6; }
</style>
""", unsafe_allow_html=True)

MODES = {
    "chitchat":     ("#A78BFA", "conversational"),
    "direct":       ("#34D399", "verified answer"),
    "would_rag":    ("#94A3B8", "closest stored answer"),
    "rag":          ("#60A5FA", "composed from sources"),
    "rag_blocked":  ("#F87171", "blocked by guardrail"),
    "llm_error":    ("#F87171", "model unavailable"),
    "out_of_scope": ("#F87171", "out of scope"),
    "fallback":     ("#F87171", "no confident match"),
}

STARTERS = [
    "How do I register for this year?",
    "I was ill and missed my deadline",
    "How do I get a transcript?",
    "I lost my student card",
]


@st.cache_resource(show_spinner=False)
def load_retriever():
    return Retriever()


with st.spinner("Loading…"):
    retriever = load_retriever()

CATS = sorted({i["category"] for i in retriever.searchable})

if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    if MARK.exists():
        st.image(str(MARK), width=38)
    st.markdown("<div class='sb-title'>Student Services</div>"
                "<div class='sb-sub'>University of Edinburgh &middot; FAQ assistant</div>",
                unsafe_allow_html=True)

    st.divider()

    st.markdown("<div class='sb-h'>Settings</div>", unsafe_allow_html=True)
    use_llm = st.toggle("Compose answers with the model", value=False,
                        help="Off: verified answers are returned as written. "
                             "On: a local model rephrases and combines them.")
    st.caption(f"`{OLLAMA_MODEL}` · runs on this machine")
    show_debug = st.checkbox("Show retrieval details", value=False)

    st.divider()

    st.markdown("<div class='sb-h'>Knowledge base</div>"
                f"<div class='kb'>"
                f"<div><b>{len(retriever.searchable)}</b><span>intents</span></div>"
                f"<div><b>{len(retriever.texts)}</b><span>phrasings</span></div>"
                f"<div><b>{len(CATS)}</b><span>topics</span></div>"
                f"</div>", unsafe_allow_html=True)
    st.caption("Registration · Fees · Exams · Assessment support · Documents · Services")

    st.divider()

    st.markdown("<div class='sb-h'>How it works</div>"
                "<ul class='steps'>"
                "<li>Your wording is spell-corrected, then matched by meaning</li>"
                "<li>A confident match returns the verified answer directly</li>"
                "<li>An unclear or multi-part question goes to a local model, which "
                "may only rephrase the sources</li>"
                "<li>Invented links or emails are rejected automatically</li>"
                "<li>If nothing matches, it says so rather than guessing</li>"
                "</ul>", unsafe_allow_html=True)

    st.divider()

    st.markdown(
        "<div class='proj'><b>About this project</b>"
        "<p>A student project for the Analyse Big Data module — not affiliated with, "
        "endorsed by, or operated by the University of Edinburgh.</p>"
        "<p style='margin-top:.4rem'>Answers come from a dataset of 38 entries "
        "compiled by hand from the University's public pages and verified on "
        "16 December 2026. Procedures change — always confirm on the linked page.</p>"
        "</div>", unsafe_allow_html=True)

    st.write("")
    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------- masthead
st.markdown(
    "<div class='pill'><i></i>Local · Verified sources · Offline</div>"
    "<div class='mast'><h1>Student questions,<em>answered instantly.</em></h1>"
    "<p>Registration, exams, fees, documents and student services — answered from "
    "<b>official University of Edinburgh pages</b>, with the source attached to "
    "every reply.</p></div>",
    unsafe_allow_html=True)

# ----------------------------------------------------------------- starters
if not st.session_state.messages:
    cols = st.columns(2)
    for n, s in enumerate(STARTERS):
        if cols[n % 2].button(s, key=f"s{n}", use_container_width=True):
            st.session_state.pending = s
            st.rerun()

# ----------------------------------------------------------------- history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"],
                         avatar=BOT_AVATAR if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.markdown(msg["meta"], unsafe_allow_html=True)

# ----------------------------------------------------------------- input
question = st.chat_input("Ask a question")
if "pending" in st.session_state:
    question = st.session_state.pop("pending")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        decision, payload = pipeline.route(question, retriever, use_llm=use_llm)

        if decision == "rag":
            hits, corrections = payload, retriever.normalize(question)[1]
            box, acc = st.empty(), []
            try:
                for piece in generator.stream(question, hits):
                    acc.append(piece)
                    box.markdown("".join(acc) + "▌")
                text = guardrails.strip_meta("".join(acc))
                ok, reason = guardrails.validate(text, hits)
                top, score = hits[0]
                if ok:
                    res = {"mode": "rag", "text": text, "tag": top["tag"],
                           "score": score, "corrections": corrections,
                           "sources": [i["link"] for i, _ in hits if i.get("link")]}
                else:
                    res = {"mode": "rag_blocked", "text": top["responses"][0],
                           "tag": top["tag"], "score": score, "reason": reason,
                           "corrections": corrections,
                           "sources": [top["link"]] if top.get("link") else []}
            except Exception as exc:
                top, score = hits[0]
                res = {"mode": "llm_error", "text": top["responses"][0],
                       "tag": top["tag"], "score": score, "corrections": corrections,
                       "sources": [top["link"]] if top.get("link") else [],
                       "error": f"{type(exc).__name__}: {exc}"}
            box.empty()
        else:
            res = payload

        text = res["text"]
        links = "  \n".join(f"[{u.split('/')[2]}]({u})" for u in res.get("sources", []) if u)
        if links:
            text = f"{text}\n\n{links}"
        st.markdown(text)

        colour, label = MODES.get(res["mode"], ("#94A3B8", res["mode"]))
        meta = (f"<div class='meta'><span class='dot' style='background:{colour}'></span>"
                f"{label} &nbsp;·&nbsp; <b>{res['score']:.2f}</b>")
        if show_debug and res.get("tag"):
            meta += f" &nbsp;·&nbsp; {res['tag']}"
        if res.get("corrections"):
            meta += " &nbsp;·&nbsp; read as " + ", ".join(b for _, b in res["corrections"])
        meta += "</div>"
        st.markdown(meta, unsafe_allow_html=True)

        if res.get("reason"):
            st.caption(f"The model's answer was rejected — {res['reason']}. "
                       "Showing the verified answer instead.")
        if res.get("error"):
            st.caption(f"Model unavailable ({res['error']}). Showing the verified answer.")

        if res.get("suggestions"):
            st.caption("Related topics: " +
                       " · ".join(s["tag"].replace("_", " ")
                                  for s in res["suggestions"][:3]))

        if show_debug:
            with st.expander("Retrieval"):
                q_used = retriever.normalize(question)[0]
                if q_used != question:
                    st.caption(f"query: {q_used}")
                for intent, score in retriever.search(q_used, k=4):
                    st.markdown(f"`{score:.3f}` &nbsp; {intent['tag']}",
                                unsafe_allow_html=True)

    st.session_state.messages.append({"role": "assistant", "content": text,
                                      "meta": meta})

# ----------------------------------------------------------------- footer
st.markdown(
    "<div class='foot'>Student project. Not affiliated with the University of "
    "Edinburgh. Answers may be out of date — confirm on the linked page.</div>",
    unsafe_allow_html=True)
