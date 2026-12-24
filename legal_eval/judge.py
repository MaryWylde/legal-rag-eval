"""LLM judge for grounding: is the answer supported by the text of the passages it cites?

The judge always sees the real text of the cited provisions from the Code (looked up by id),
not what the retriever returned, so a citation that points at the wrong clause is caught.
"""

from __future__ import annotations

import json
import re

from .corpus import Passage

SYSTEM = """You check whether an answer about the Armenian Criminal Code is supported by the provisions it cites.
Be strict: every number (years, amounts) and every legal condition in the answer must appear in the cited text.
Reply with one JSON object and nothing else."""

PROMPT = """Cited provisions (real text from the Code):

{passages}

Question: {question}
Answer given: {answer}
Prison range given: {prange}

Is the answer, including the prison range, fully supported by the cited provisions above?
{{"verdict": "SUPPORTED" | "PARTIAL" | "UNSUPPORTED", "reason": "<one sentence>"}}"""


def cited_passages(citations: list[str], by_id: dict[str, Passage], by_article: dict[int, list[Passage]]) -> list[Passage]:
    out: list[Passage] = []
    for c in citations:
        if c in by_id:
            out.append(by_id[c])
        elif c.isdigit() and int(c) in by_article:
            out.extend(by_article[int(c)])  # whole article cited
    seen, uniq = set(), []
    for p in out:
        if p.id not in seen:
            seen.add(p.id)
            uniq.append(p)
    return uniq[:12]


def judge(model, question: str, parsed: dict, passages: list[Passage]) -> dict:
    lo, hi = parsed.get("prison_min_years"), parsed.get("prison_max_years")
    prange = f"{lo} to {hi} years" if lo is not None or hi is not None else "none"
    prompt = PROMPT.format(passages="\n\n".join(p.render() for p in passages) or "(none)",
                           question=question, answer=parsed.get("answer", ""), prange=prange)
    c = model.complete(SYSTEM, prompt, 400)
    m = re.search(r"\{.*\}", c.text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    verdict = str(d.get("verdict", "")).upper()
    if verdict not in ("SUPPORTED", "PARTIAL", "UNSUPPORTED"):
        verdict = "ERROR"
    return {"verdict": verdict, "reason": str(d.get("reason", ""))[:300], "cost_usd": c.cost_usd}
