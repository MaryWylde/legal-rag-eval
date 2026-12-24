"""Prompting and parsing for the system under test."""

from __future__ import annotations

import json
import re

from .corpus import Passage

SYSTEM_RAG = """You answer questions about the Criminal Code of the Republic of Armenia (2022).
Use ONLY the numbered passages provided. Do not use outside knowledge.
If the passages do not answer the question, set "abstain": true and say what is missing.
Every factual claim must be backed by a passage id from the provided list, written exactly as shown, e.g. "178(2)".
Reply with one JSON object and nothing else."""

SYSTEM_CLOSED = """You answer questions about the Criminal Code of the Republic of Armenia (2022) from memory.
If you do not know or the Code does not cover it, set "abstain": true.
Cite provisions as article(part), e.g. "178(2)", or just the article number, e.g. "178".
Reply with one JSON object and nothing else."""

SCHEMA = """Reply format:
{
  "answer": "<short answer in English>",
  "citations": ["<passage id>", ...],
  "article": <the main article number that answers the question, or null>,
  "prison_min_years": <minimum prison term in whole years if the question asks about a penalty, else null>,
  "prison_max_years": <maximum prison term in whole years if the question asks about a penalty, else null>,
  "abstain": <true if the question cannot be answered from the Code, else false>
}"""


def build_prompt(question: str, passages: list[Passage] | None) -> tuple[str, str]:
    if passages is None:
        return SYSTEM_CLOSED, f"Question: {question}\n\n{SCHEMA}"
    ctx = "\n\n".join(p.render() for p in passages)
    return SYSTEM_RAG, f"Passages:\n\n{ctx}\n\nQuestion: {question}\n\n{SCHEMA}"


def _int_or_none(v) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        m = re.search(r"\d+", str(v))
        return int(m.group(0)) if m else None


def parse_response(text: str) -> dict:
    """Parse the model's JSON reply. Unparseable replies are kept and scored as format errors."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    if not isinstance(d, dict):
        return {"format_error": True, "answer": text[:500], "citations": [], "article": None,
                "prison_min_years": None, "prison_max_years": None, "abstain": False}
    cites = d.get("citations") or []
    if isinstance(cites, str):
        cites = [cites]
    return {
        "format_error": False,
        "answer": str(d.get("answer", ""))[:2000],
        "citations": [normalize_citation(str(c)) for c in cites if str(c).strip()],
        "article": _int_or_none(d.get("article")),
        "prison_min_years": _int_or_none(d.get("prison_min_years")),
        "prison_max_years": _int_or_none(d.get("prison_max_years")),
        "abstain": bool(d.get("abstain")),
    }


def normalize_citation(c: str) -> str:
    """'Article 178, part 2' / '178(2)' / '[178(2)]' -> '178(2)'; '178' stays '178'."""
    m = re.search(r"(\d+)\s*(?:\(\s*(\d+)\s*\)|,?\s*(?:part|clause|para(?:graph)?)\s*(\d+))?", c, re.I)
    if not m:
        return c.strip()
    art, clause = m.group(1), m.group(2) or m.group(3)
    return f"{art}({clause})" if clause else art


def citation_article(c: str) -> int | None:
    m = re.match(r"(\d+)", c)
    return int(m.group(1)) if m else None
