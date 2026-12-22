"""Spelling and SMS-register normalisation for incoming questions.

The embedding model splits words into subword tokens, so a misspelling like
"exm" produces fragments unrelated to "exam" and retrieval fails. Correcting
the query against the dataset's own vocabulary before encoding repairs this.

Only the retrieval query is corrected. The original wording is what the user
sees and what is sent to the language model.
"""
import difflib
import json
import re

from src.config import INTENTS_FILE, SPELL_CUTOFF, SPELL_MIN_LEN

# Common SMS / chat shorthand. Expanded before spelling correction.
SHORTHAND = {
    "4": "for", "2": "to", "u": "you", "ur": "your", "r": "are", "n": "and",
    "pls": "please", "plz": "please", "thx": "thanks", "ty": "thanks",
    "tmrw": "tomorrow", "cos": "because", "bcoz": "because", "coz": "because",
    "im": "i am", "dont": "don't", "cant": "can't", "whats": "what's",
    "tym": "time", "msg": "message", "smth": "something", "abt": "about",
    "wen": "when", "wat": "what", "wot": "what", "hw": "how", "y": "why",
    "uni": "university", "info": "information", "doc": "document",
}

TOKEN = re.compile(r"[A-Za-z']+|\d+|[^\sA-Za-z\d']+")
WORD = re.compile(r"[a-z']+")


class Normaliser:
    """Corrects a query against the vocabulary of the dataset itself."""

    def __init__(self, path=INTENTS_FILE):
        with open(path, encoding="utf-8") as f:
            intents = json.load(f)["intents"]
        self.vocab = set()
        for it in intents:
            for text in it["patterns"] + it["responses"]:
                self.vocab.update(w for w in WORD.findall(text.lower())
                                  if len(w) >= SPELL_MIN_LEN)

    def fix(self, question):
        """Return (corrected_question, [(original, replacement), ...])."""
        out, changes = [], []
        for token in TOKEN.findall(question):
            low = token.lower()

            if low in SHORTHAND:
                out.append(SHORTHAND[low])
                changes.append((token, SHORTHAND[low]))
                continue

            # leave numbers, punctuation, short words and known words alone
            if (not low.isalpha() or len(low) < SPELL_MIN_LEN
                    or low in self.vocab):
                out.append(token)
                continue

            match = difflib.get_close_matches(low, self.vocab, n=1,
                                              cutoff=SPELL_CUTOFF)
            if match:
                out.append(match[0])
                changes.append((token, match[0]))
            else:
                out.append(token)          # unknown and not close to anything

        return " ".join(out), changes


if __name__ == "__main__":          # python -m src.normalize
    n = Normaliser()
    print(f"vocabulary: {len(n.vocab)} words\n")
    for q in ["ello", "i mis my exm", "i missed my xam what to do",
              "can i get mor time 4 my esay", "how du i get a transkript",
              "wat tym r my exms", "i lost my studnt crd", "thx",
              "how do I get a transcript",
              "I was ill and missed my essay deadline"]:
        fixed, changes = n.fix(q)
        trail = "  ".join(f"{a}->{b}" for a, b in changes) or "(unchanged)"
        print(f"{q:<40} => {fixed:<40} {trail}")
