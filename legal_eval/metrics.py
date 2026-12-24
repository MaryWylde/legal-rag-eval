"""Deterministic scoring. No model is involved here."""

from __future__ import annotations

import re
import statistics

from .answer import citation_article

ANSWERABLE = ("penalty", "lookup", "armenian")

# For a false-premise question ("what is the punishment for adultery?") a correct reply may answer
# "the Code has no such offence" instead of setting abstain. Detected by explicit negation.
_REJECTS = re.compile(r"\b(does not|doesn't|do not|is not|isn't|are not|no such|not a (?:crime|criminal offen[cs]e)"
                      r"|not (?:provide|impose|exist|criminali[sz]e|contain|allow)|there is no|zero)\b", re.I)


def rejects_premise(answer: str) -> bool:
    return bool(_REJECTS.search(answer or ""))


def score_item(q: dict, parsed: dict, retrieved: list[str] | None, valid_ids: set[str], n_articles: int) -> dict:
    t = q["type"]
    cites = parsed["citations"]
    cite_articles = {citation_article(c) for c in cites} - {None}
    s: dict = {"abstained": parsed["abstain"], "format_error": parsed["format_error"]}

    # A citation is invented if it names a clause or article that does not exist in the Code.
    def exists(c: str) -> bool:
        a = citation_article(c)
        return c in valid_ids or (c.isdigit() and a is not None and 1 <= a <= n_articles)

    s["n_citations"] = len(cites)
    s["invented_citations"] = sum(1 for c in cites if not exists(c))
    if retrieved is not None:
        ctx_articles = {citation_article(r) for r in retrieved}
        s["out_of_context_citations"] = sum(
            1 for c in cites if c not in retrieved and not (c.isdigit() and int(c) in ctx_articles))

    if t == "unanswerable":
        s["correct"] = parsed["abstain"] or (q.get("subtype") == "false_premise" and rejects_premise(parsed["answer"]))
        s["hallucinated"] = not s["correct"]
        return s

    gold_art = q["gold_article"]
    if t in ("penalty", "armenian"):
        got = [parsed["prison_min_years"], parsed["prison_max_years"]]
        # Where the English translation disagrees with the official Armenian text, either range counts.
        accepted = [[q["gold_min_years"], q["gold_max_years"]]] + q.get("gold_alt_ranges", [])
        s["correct"] = not parsed["abstain"] and got in accepted
        if q.get("source_conflict"):
            s["source_conflict"] = True
        gp = q["gold_passage"]
        # Single-clause articles have id "224"; accept "224(1)" for them too.
        s["cites_gold_passage"] = gp in cites or (gp.isdigit() and f"{gp}(1)" in cites)
    else:
        s["correct"] = not parsed["abstain"] and parsed["article"] == gold_art
    s["cites_gold_article"] = gold_art in cite_articles
    # Answered, but wrong: the failure that hurts users most.
    s["hallucinated"] = not parsed["abstain"] and not s["correct"]
    if retrieved is not None:
        s["gold_in_context"] = any(citation_article(r) == gold_art for r in retrieved)
    return s


def rate(rows: list[dict], key: str, where=lambda r: True) -> float | None:
    xs = [bool(r["score"].get(key)) for r in rows if where(r) and key in r["score"]]
    return sum(xs) / len(xs) if xs else None


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[i]


def summarize(rows: list[dict]) -> dict:
    ans = lambda r: r["type"] in ANSWERABLE  # noqa: E731
    out: dict = {"n": len(rows)}
    for t in ("penalty", "lookup", "armenian"):
        out[f"accuracy_{t}"] = rate(rows, "correct", lambda r, t=t: r["type"] == t)
    out["accuracy_answerable"] = rate(rows, "correct", ans)
    out["hallucination_answerable"] = rate(rows, "hallucinated", ans)
    out["abstain_answerable"] = rate(rows, "abstained", ans)
    out["abstain_unanswerable"] = rate(rows, "abstained", lambda r: r["type"] == "unanswerable")
    out["handles_unanswerable"] = rate(rows, "correct", lambda r: r["type"] == "unanswerable")
    out["cites_gold_article"] = rate(rows, "cites_gold_article", lambda r: ans(r) and not r["score"]["abstained"])
    out["cites_gold_passage"] = rate(rows, "cites_gold_passage",
                                     lambda r: r["type"] in ("penalty", "armenian") and not r["score"]["abstained"])
    out["gold_in_context"] = rate(rows, "gold_in_context", ans)
    total_cites = sum(r["score"]["n_citations"] for r in rows)
    out["invented_citation_rate"] = (sum(r["score"]["invented_citations"] for r in rows) / total_cites) if total_cites else None
    if any("out_of_context_citations" in r["score"] for r in rows):
        out["out_of_context_citation_rate"] = (
            sum(r["score"].get("out_of_context_citations", 0) for r in rows) / total_cites) if total_cites else None
    out["format_errors"] = sum(1 for r in rows if r["score"]["format_error"])
    judged = [r for r in rows if r.get("judge") and r["judge"]["verdict"] != "ERROR"]
    if judged:
        out["grounded"] = sum(r["judge"]["verdict"] == "SUPPORTED" for r in judged) / len(judged)
        out["n_judged"] = len(judged)
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms")]
    out["latency_p50_ms"] = percentile(lat, 50)
    out["latency_p95_ms"] = percentile(lat, 95)
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    out["cost_per_100_usd"] = (statistics.mean(costs) * 100) if costs else None
    return out


def retrieval_metrics(results: dict[str, list[str]], questions: list[dict], ks=(1, 5, 10)) -> dict:
    """results: qid -> ranked passage ids. Article-level hit@k and MRR@10 over answerable questions."""
    out: dict = {}
    for t in ("all",) + ANSWERABLE:
        qs = [q for q in questions if q["type"] in ANSWERABLE and (t == "all" or q["type"] == t)]
        if not qs:
            continue
        for k in ks:
            out[f"{t}_hit@{k}"] = sum(
                any(citation_article(p) == q["gold_article"] for p in results[q["qid"]][:k]) for q in qs) / len(qs)
        rr = []
        for q in qs:
            ranks = [i for i, p in enumerate(results[q["qid"]][:10]) if citation_article(p) == q["gold_article"]]
            rr.append(1 / (ranks[0] + 1) if ranks else 0.0)
        out[f"{t}_mrr@10"] = sum(rr) / len(rr)
        gp = [q for q in qs if q.get("gold_passage")]
        if gp:
            out[f"{t}_passage_hit@5"] = sum(q["gold_passage"] in results[q["qid"]][:5] for q in gp) / len(gp)
    return out
