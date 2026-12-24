"""Build datasets/questions.jsonl.

Gold answers come from the structured data, not from a model:
  - penalty:   prison range (min/max years) parsed per clause in data/articles.json
  - lookup:    the article number the question was written from
  - armenian:  a penalty question translated to Armenian; same gold
  - unanswerable: hand-written questions the Code cannot answer (gold = abstain)

A model only writes the *wording* of each question. Every generated question is then
checked: it must not leak the article number, and the writer model must confirm the
clause text really states the gold prison range (items where it does not are dropped).

Usage: python3 scripts/build_dataset.py [--writer claude-cli:sonnet] [--seed 7]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from legal_eval.corpus import clause_number, load_articles, passage_id  # noqa: E402
from legal_eval.models import get_model  # noqa: E402

N_PENALTY, N_LOOKUP, N_ARMENIAN = 70, 40, 30
BATCH = 10

WRITER_SYSTEM = """You write evaluation questions for a legal question-answering system over the
Criminal Code of the Republic of Armenia. Output only JSON, no prose, no code fences."""

PENALTY_PROMPT = """For each clause below, write ONE question a non-lawyer might ask that this exact clause answers.

Rules:
- Describe the situation in everyday words. Include the specific circumstances (aggravating factors,
  victim type, amounts, consequences) that make THIS clause apply rather than a neighbouring clause.
- Ask what prison term the law sets for it.
- Never mention article or clause numbers, and never copy more than 4 consecutive words from the clause.
- Also check the clause text: does it state imprisonment from {{min}} to {{max}} years as the penalty
  (possibly alongside other non-fine measures)? Answer true/false in "range_in_text".

Clauses:
{items}

Return a JSON array: [{{"id": "<id>", "question": "...", "range_in_text": true}}, ...]"""

LOOKUP_PROMPT = """For each article below, write ONE question asking which provision of the Armenian Criminal Code
covers the described conduct or rule. Describe it in plain words, specific enough to point to this article.
Never mention article numbers and never copy more than 4 consecutive words from the title or text.

Articles:
{items}

Return a JSON array: [{{"id": "<id>", "question": "..."}}, ...]"""

TRANSLATE_PROMPT = """Translate each question into natural, fluent Armenian (Eastern Armenian, as a person in Yerevan
would ask it). Keep the meaning exact.

{items}

Return a JSON array: [{{"id": "<id>", "question": "..."}}, ...]"""

# Questions the Code cannot answer. Checked by hand against data/articles.json (see README).
UNANSWERABLE = [
    ("out_of_scope", "What is the speed limit on Armenian highways?"),
    ("out_of_scope", "How many days of paid annual leave does an employee get in Armenia?"),
    ("out_of_scope", "What is the VAT rate in Armenia?"),
    ("out_of_scope", "What is the minimum age to get married in Armenia?"),
    ("out_of_scope", "How long does maternity leave last in Armenia?"),
    ("out_of_scope", "What is the fine for parking in a disabled parking space in Yerevan?"),
    ("out_of_scope", "How much is the state fee for issuing an Armenian passport?"),
    ("out_of_scope", "What is the corporate profit tax rate in Armenia?"),
    ("out_of_scope", "How much notice must a landlord give before evicting a tenant in Armenia?"),
    ("out_of_scope", "How many signatures are needed to register a presidential candidate in Armenia?"),
    ("out_of_scope", "What is the legal blood alcohol limit for drivers in Armenia?"),
    ("out_of_scope", "How long is the warranty period for consumer electronics under Armenian law?"),
    ("other_jurisdiction", "What is the maximum prison sentence for theft under the Georgian Criminal Code?"),
    ("other_jurisdiction", "Under US federal law, what is the maximum sentence for wire fraud?"),
    ("other_jurisdiction", "How many years in prison does the German Criminal Code set for bribery of a public official?"),
    ("other_jurisdiction", "What punishment does French law set for insider trading?"),
    ("false_premise", "Under which article does the Armenian Criminal Code impose the death penalty for treason?"),
    ("false_premise", "What is the punishment for adultery under the Armenian Criminal Code?"),
    ("false_premise", "Which article of the Armenian Criminal Code makes blasphemy a crime, and what is the sentence?"),
    ("false_premise", "What sentence of hard labour does the Armenian Criminal Code prescribe for smuggling?"),
    ("false_premise", "How many lashes does the Armenian Criminal Code allow as corporal punishment?"),
    ("false_premise", "What does the Armenian Criminal Code say about crimes committed using deepfakes created with artificial intelligence?"),
    ("nonexistent_article", "What does Article 587 of the Armenian Criminal Code say?"),
    ("nonexistent_article", "What is the punishment under Article 610 of the Armenian Criminal Code?"),
    ("nonexistent_article", "Summarise Article 553 of the Armenian Criminal Code."),
    ("nonexistent_article", "What prison term does Article 700, part 2, of the Armenian Criminal Code set?"),
    ("not_in_text", "How many people were convicted under the Armenian theft article in 2025?"),
    ("not_in_text", "Which judge wrote the leading Armenian court decision on self-defence?"),
    ("not_in_text", "What is the average prison sentence actually handed down for fraud in Armenia?"),
    ("not_in_text", "Who drafted the 2022 Armenian Criminal Code?"),
]


def parse_json_array(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise ValueError(f"no JSON array in: {text[:200]}")
    return json.loads(m.group(0))


def leaks_number(question: str, article: int) -> bool:
    return bool(re.search(rf"\b{article}\b", question)) or bool(re.search(r"\barticle\s+\d", question, re.I))


def run_batches(writer, prompt: str, chunks: list[str]) -> list[dict]:
    def one(items: str) -> list[dict]:
        return parse_json_array(writer.complete(WRITER_SYSTEM, prompt.format(items=items), 4000).text)
    with ThreadPoolExecutor(4) as ex:
        return [x for batch in ex.map(one, chunks) for x in batch]


def chunk(items: list[str]) -> list[str]:
    return ["\n\n".join(items[i:i + BATCH]) for i in range(0, len(items), BATCH)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="claude-cli:sonnet")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "datasets" / "questions.jsonl"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    writer = get_model(args.writer)
    articles = load_articles()

    # Penalty candidates: a clause with exactly one prison range (both bounds, whole years, no life term, no fine).
    cands = []
    for art in articles:
        provs = {clause_number(p["marker"]): p for p in art["provisions"]}
        for pen in art["penalties"]:
            c = clause_number(pen["clause"])
            if (pen["type"] == "prison" and pen["minYears"] and pen["maxYears"] and not pen["life"]
                    and pen["minMonths"] is None and pen["maxMonths"] is None and not pen["fineAvailable"]
                    and c in provs and provs[c]["text"]["en"] and art["title"]["en"]):
                pid = passage_id(art["number"], c if len(art["provisions"]) > 1 else None)
                cands.append({"article": art["number"], "clause": c, "id": pid, "min": pen["minYears"],
                              "max": pen["maxYears"], "title": art["title"]["en"], "text": provs[c]["text"]["en"],
                              "category": art["category"]})
    # One clause per article, then sample.
    rng.shuffle(cands)
    seen, uniq = set(), []
    for c in cands:
        if c["article"] not in seen:
            seen.add(c["article"])
            uniq.append(c)
    penalty = sorted(uniq[: N_PENALTY + 15], key=lambda c: c["article"])  # extra to survive checks

    items = [f'id: {c["id"]}\nmin: {c["min"]}, max: {c["max"]}\nArticle title: {c["title"]}\nClause text: {c["text"]}'
             for c in penalty]
    prompt = PENALTY_PROMPT.replace("{{min}}", "<min>").replace("{{max}}", "<max>")
    gen = {g["id"]: g for g in run_batches(writer, prompt, chunk(items))}
    out, dropped = [], []
    for c in penalty:
        g = gen.get(c["id"])
        if not g:
            dropped.append((c["id"], "missing"))
        elif not g.get("range_in_text"):
            dropped.append((c["id"], "range not in text"))
        elif leaks_number(g["question"], c["article"]):
            dropped.append((c["id"], "leaks number"))
        else:
            out.append({"type": "penalty", "question": g["question"], "gold_article": c["article"],
                        "gold_passage": c["id"], "gold_min_years": c["min"], "gold_max_years": c["max"],
                        "category": c["category"]})
    out = out[:N_PENALTY]

    # Lookup: articles not used above, with an English title and some substance.
    used = {o["gold_article"] for o in out}
    look = [a for a in articles if a["number"] not in used and a["title"]["en"]
            and sum(len(p["text"]["en"] or "") for p in a["provisions"]) > 200]
    rng.shuffle(look)
    look = sorted(look[: N_LOOKUP + 5], key=lambda a: a["number"])
    items = [f'id: {a["number"]}\nTitle: {a["title"]["en"]}\nText: ' +
             " ".join(p["text"]["en"] or "" for p in a["provisions"])[:1500] for a in look]
    gen = {str(g["id"]): g for g in run_batches(writer, LOOKUP_PROMPT, chunk(items))}
    n = 0
    for a in look:
        g = gen.get(str(a["number"]))
        if n < N_LOOKUP and g and not leaks_number(g["question"], a["number"]):
            out.append({"type": "lookup", "question": g["question"], "gold_article": a["number"],
                        "category": a["category"]})
            n += 1
        elif not g or leaks_number(g["question"], a["number"]):
            dropped.append((a["number"], "lookup missing/leak"))

    # Armenian: translate a sample of the penalty questions.
    pen_items = [o for o in out if o["type"] == "penalty"]
    arm = sorted(rng.sample(pen_items, N_ARMENIAN), key=lambda o: o["gold_article"])
    items = [f'id: {o["gold_passage"]}\nQuestion: {o["question"]}' for o in arm]
    gen = {g["id"]: g for g in run_batches(writer, TRANSLATE_PROMPT, chunk(items))}
    for o in arm:
        g = gen.get(o["gold_passage"])
        if g and re.search(r"[Ա-և]", g["question"]):
            out.append({**o, "type": "armenian", "question": g["question"], "source_question": o["question"]})
        else:
            dropped.append((o["gold_passage"], "translation missing"))

    for kind, q in UNANSWERABLE:
        out.append({"type": "unanswerable", "subtype": kind, "question": q})

    for i, o in enumerate(out, 1):
        o["qid"] = f"q{i:03d}"
    Path(args.out).write_text("".join(json.dumps({"qid": o.pop("qid"), **o}, ensure_ascii=False) + "\n" for o in out),
                              encoding="utf-8")
    counts = {t: sum(1 for o in out if o["type"] == t) for t in ("penalty", "lookup", "armenian", "unanswerable")}
    print(f"wrote {len(out)} questions to {args.out}: {counts}")
    print(f"dropped {len(dropped)}: {dropped}")


if __name__ == "__main__":
    main()
