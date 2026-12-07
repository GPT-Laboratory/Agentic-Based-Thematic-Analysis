"""
Custom CrewAI tools.

``QuoteVerifierTool`` lets the open-coding agent check that its supporting
quote is copied *verbatim* from the original segment. This grounds every code
in the data (a core trustworthiness requirement in qualitative research) and
the same check is re-run deterministically by the pipeline after the agent
answers.
"""

from __future__ import annotations

import difflib
import re
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[‘’“”\"'`]", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def quote_match(quote: str, source: str) -> tuple[bool, float]:
    """Return (verified, score). Exact (normalised) substring = 1.0."""
    q, src = _norm(quote), _norm(source)
    if not q:
        return False, 0.0
    if q in src:
        return True, 1.0
    # best fuzzy match over windows of the same length
    qw, sw = q.split(), src.split()
    n = len(qw)
    best = 0.0
    for i in range(0, max(1, len(sw) - n + 1)):
        window = " ".join(sw[i:i + n])
        best = max(best, difflib.SequenceMatcher(None, q, window).ratio())
        if best > 0.98:
            break
    return best >= 0.9, round(best, 3)


class QuoteInput(BaseModel):
    quote: str = Field(..., description="The exact quote you intend to use.")


class QuoteVerifierTool(BaseTool):
    name: str = "verify_quote"
    description: str = (
        "Checks whether a quote appears verbatim in the ORIGINAL segment text. "
        "Use it for every supporting_quote before giving your final answer. "
        "Returns VERIFIED or NOT FOUND with the closest match score."
    )
    args_schema: Type[BaseModel] = QuoteInput
    source_text: str = ""

    def _run(self, quote: str) -> str:
        ok, score = quote_match(quote, self.source_text)
        if ok and score == 1.0:
            return "VERIFIED: the quote appears verbatim in the segment."
        if ok:
            return (f"NEARLY VERIFIED (similarity {score}). Copy the wording "
                    "exactly from the segment.")
        return (f"NOT FOUND (best similarity {score}). Choose a passage copied "
                "exactly from the segment text.")


# --------------------------------------------------------------------------- #
# Key points must be EXACT text from the input
# --------------------------------------------------------------------------- #
def exact_span(candidate: str, source: str, min_ratio: float = 0.85) -> tuple[str, str, float]:
    """Return (text, status, score) where ``text`` is guaranteed to be copied from ``source``.

    status:
      exact      the candidate occurs in the source (identical, or differing only in
                 whitespace / quote characters); the ORIGINAL source wording is returned
      repaired   the model changed a few words; the closest passage of the source
                 (similarity >= min_ratio) is returned instead
      not_found  no passage of the source is close enough; the candidate is returned
                 unchanged and must be treated as invalid
    """
    cand = (candidate or "").strip().strip("\"'“”‘’").strip()
    if not cand:
        return "", "not_found", 0.0
    if cand in source:
        return cand, "exact", 1.0
    # tolerate whitespace / quote-character differences, but return the source wording
    words = [re.escape(w) for w in re.split(r"\s+", _norm_quotes(cand)) if w]
    if words:
        pattern = r"\s+".join(words)
        m = re.search(pattern, _norm_quotes(source))
        if m:
            return source[m.start():m.end()], "exact", 1.0
    # fuzzy: best window of source words with a similar length
    toks = list(re.finditer(r"\S+", source))
    n = len(cand.split())
    target = _norm(cand)
    best, best_span = 0.0, None
    for size in range(max(1, n - 3), n + 4):
        for i in range(0, max(1, len(toks) - size + 1)):
            j = min(len(toks), i + size) - 1
            span = source[toks[i].start():toks[j].end()]
            r = difflib.SequenceMatcher(None, target, _norm(span)).ratio()
            if r > best:
                best, best_span = r, span
    if best_span is not None and best >= min_ratio:
        return best_span, "repaired", round(best, 3)
    return cand, "not_found", round(best, 3)


def _norm_quotes(s: str) -> str:
    """Map curly quotes/dashes to plain ones without changing string length."""
    return s.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"}))
