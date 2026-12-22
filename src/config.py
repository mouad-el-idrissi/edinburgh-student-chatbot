"""Central configuration. Every tunable number lives here, not scattered in the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# load secrets from .env (never commit or share that file)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PROMPTS = ROOT / "prompts"

INTENTS_FILE = DATA / "intents_edinburgh.json"
TEST_FILE = DATA / "test_questions.csv"
LOG_FILE = DATA / "unanswered_log.csv"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHITCHAT_CATEGORIES = {"Conversation"}   # out_of_scope stays searchable: it is the OOS defence

# routing thresholds - TUNE THESE on your validation set, do not trust the defaults
HIGH = 0.75     # measured: 33.8% of questions skip the LLM, 88.2% correct (accuracy plateau)
LOW = 0.50      # measured: keeps 90.5% of real questions; the out_of_scope tag check is the main OOS defence
TOP_K = 3
MARGIN = 0.12   # drop retrieved intents more than this below the best one

LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 250

# a greeting must beat this, and beat the knowledge score, to be treated as chitchat
CHITCHAT_HIGH = 0.70

# --- LLM -----------------------------------------------------------------
# Ollama, running locally: free, unlimited, offline.
OLLAMA_MODEL = "qwen2.5:7b"    # 3B added details not in the context; see report
SYSTEM_PROMPT_FILE = "system_v2.txt"    # versioned: compare v1 vs v2 in your report

# --- query normalisation -------------------------------------------------
# Misspellings break subword tokenisation, so the retrieval query is corrected
# against the dataset's own vocabulary first. The original wording is kept for
# display and for the language model.
SPELLFIX = True
SPELL_CUTOFF = 0.78     # difflib similarity needed to accept a correction
SPELL_MIN_LEN = 3       # words shorter than this are never corrected
