"""Mechanical checks on what the LLM wrote.

The system prompt *asks* the model not to invent references. This module
*verifies* it. A rule is a request; this is a guarantee.
"""
import re

# URLs and email addresses - the references that actually hurt when invented
REF = re.compile(r'https?://[^\s<>"\')\],]+|[\w.+-]+@[\w-]+\.[\w.]+')

ALWAYS_ALLOWED = ("https://edhelp.ed.ac.uk",)   # the fallback link in rule 2


def _context_text(hits):
    parts = []
    for intent, _score in hits:
        parts.extend(intent["responses"])
        if intent["link"]:
            parts.append(intent["link"])
    parts.extend(ALWAYS_ALLOWED)
    return " ".join(parts)


def validate(answer, hits):
    """Return (ok, reason). ok=False means the answer must not be shown."""
    context = _context_text(hits)

    for raw in REF.findall(answer):
        ref = raw.rstrip(".,;:)\u2019'\"")
        if ref not in context:
            return False, f"invented reference: {ref}"

    if not answer.strip():
        return False, "empty answer"

    return True, ""


def strip_meta(answer):
    """Remove the 'Based on the context...' preamble small models like to add."""
    patterns = [
        # "Based on the context provided," / "According to the passages above:"
        r'^\s*(based on|according to|from)\s+(the\s+)?(provided\s+)?'
        r'(context|passages?|information|reference[s]?)[^,.:]{0,40}[,.:]\s*',
        # "The context states that ..."
        r'^\s*(the\s+)?context\s+(provided\s+)?(states|says|indicates)[^,.:]{0,40}[,.:]\s*',
    ]
    out = answer
    for p in patterns:
        out = re.sub(p, "", out, flags=re.IGNORECASE)
    return out.strip() or answer.strip()


if __name__ == "__main__":
    fake_hits = [({"responses": ["Email examinations@ed.ac.uk about clashes."],
                   "link": "https://registryservices.ed.ac.uk/exams"}, 0.7)]
    for text in [
        "Contact examinations@ed.ac.uk. https://registryservices.ed.ac.uk/exams",
        "Contact extensions@ed.ac.uk instead.",
        "Based on the context provided, email examinations@ed.ac.uk.",
    ]:
        ok, why = validate(text, fake_hits)
        print(f"{'PASS' if ok else 'BLOCK':<6} {why:<34} | {strip_meta(text)[:60]}")
