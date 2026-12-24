"""CLI.

  python3 -m legal_eval retrieval                       # retriever-only metrics (no LLM)
  python3 -m legal_eval run --model claude-cli:haiku --retriever hybrid [--judge claude-cli:opus]
  python3 -m legal_eval report                          # aggregate every run in results/raw into results/report.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .answer import build_prompt, parse_response
from .corpus import article_count, load_passages
from .judge import cited_passages, judge
from .metrics import ANSWERABLE, retrieval_metrics, score_item, summarize
from .models import get_model
from .retrieve import BM25, Dense, Hybrid, build

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "datasets" / "questions.jsonl"
RAW = ROOT / "results" / "raw"
ARMENIAN = re.compile(r"[\u0531-\u0587]")
TRANSLATE_SYSTEM = ("Translate the user's question into English for a legal search engine. "
                    "Keep legal terms precise. Reply with the translation only.")


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-")


def cmd_retrieval(args) -> None:
    passages = load_passages()
    qs = load_questions()
    bm25, dense, dense_bi = BM25(passages), Dense(passages), Dense(passages, bilingual=True)
    dense.embed_queries([q["question"] for q in qs])
    dense_bi._qcache = dense._qcache  # same query embeddings
    retrievers = {"bm25": bm25, "dense": dense, "dense-bi": dense_bi,
                  "hybrid": Hybrid(bm25, dense), "hybrid-bi": Hybrid(bm25, dense_bi)}
    table = {}
    for name, r in retrievers.items():
        res = {q["qid"]: [p.id for p, _ in r.search(q["question"], 10)] for q in qs}
        table[name] = retrieval_metrics(res, qs)
    # Same retriever, but with the English search queries a translate run actually used.
    for path in sorted(RAW.glob("*-translate.jsonl")):
        used = {json.loads(l)["qid"]: json.loads(l)["search_query"] for l in path.read_text().splitlines()}
        if not all(q["qid"] in used for q in qs):
            continue
        dense.embed_queries(list(used.values()))
        r = Hybrid(bm25, dense_bi)
        res = {q["qid"]: [p.id for p, _ in r.search(used[q["qid"]], 10)] for q in qs}
        table["hybrid-bi + translated query"] = retrieval_metrics(res, qs)
        break
    out = ROOT / "results" / "retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2))
    print(json.dumps(table, indent=2))


def cmd_run(args) -> None:
    passages = load_passages()
    by_id = {p.id: p for p in passages}
    by_article: dict[int, list] = defaultdict(list)
    for p in passages:
        by_article[p.article].append(p)
    single = {str(a) for a, ps in by_article.items() if len(ps) == 1 and ps[0].clause is None}
    valid_ids = set(by_id)
    n_articles = article_count()

    qs = load_questions()
    if args.limit:
        qs = qs[: args.limit]
    retriever = build(args.retriever, passages)
    if isinstance(retriever, (Dense, Hybrid)):
        (retriever.dense if isinstance(retriever, Hybrid) else retriever).embed_queries([q["question"] for q in qs])
    model = get_model(args.model)
    judge_model = get_model(args.judge) if args.judge else None

    name = args.name or (f"{slug(args.model)}__{args.retriever}" + (f"-k{args.k}" if args.retriever != "none" else "")
                         + ("-translate" if args.translate_query else ""))
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.jsonl"
    done = {json.loads(l)["qid"] for l in path.read_text().splitlines()} if path.exists() else set()
    todo = [q for q in qs if q["qid"] not in done]
    print(f"{name}: {len(todo)} to run ({len(done)} already done)", file=sys.stderr)
    lock = threading.Lock()

    def one(q: dict) -> dict:
        search_q, translation_cost, translation_ms = q["question"], 0.0, 0.0
        if args.translate_query and retriever and ARMENIAN.search(q["question"]):
            t = model.complete(TRANSLATE_SYSTEM, q["question"], 400)
            search_q, translation_cost, translation_ms = t.text.strip(), t.cost_usd or 0.0, t.latency_ms
        ctx = [p for p, _ in retriever.search(search_q, args.k)] if retriever else None
        system, user = build_prompt(q["question"], ctx)
        c = model.complete(system, user, 1024)
        parsed = parse_response(c.text)
        # "224(1)" for a single-clause article means "224".
        parsed["citations"] = [x[:-3] if x.endswith("(1)") and x[:-3] in single else x for x in parsed["citations"]]
        retrieved = [p.id for p in ctx] if ctx is not None else None
        row = {"qid": q["qid"], "type": q["type"], "question": q["question"], "search_query": search_q, "model": c.model,
               "retriever": args.retriever, "k": args.k if ctx is not None else 0, "retrieved": retrieved,
               "raw": c.text, "parsed": parsed, "latency_ms": c.latency_ms + translation_ms,
               "cost_usd": (c.cost_usd + translation_cost) if c.cost_usd is not None else None,
               "score": score_item(q, parsed, retrieved, valid_ids, n_articles)}
        if judge_model and q["type"] in ANSWERABLE and not parsed["abstain"] and parsed["citations"]:
            row["judge"] = judge(judge_model, q["question"], parsed, cited_passages(parsed["citations"], by_id, by_article))
            row["judge"]["model"] = args.judge
        return row

    with ThreadPoolExecutor(args.workers) as ex, path.open("a", encoding="utf-8") as f:
        futs = {ex.submit(one, q): q for q in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception as e:  # keep going; rerun picks up failures
                print(f"  {futs[fut]['qid']} failed: {e}", file=sys.stderr)
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(todo)}", file=sys.stderr)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    print(json.dumps(summarize(rows), indent=2))


def cmd_rescore(args) -> None:
    """Recompute deterministic scores for saved runs (after a dataset label fix). No model calls."""
    passages = load_passages()
    by_article: dict[int, int] = defaultdict(int)
    for p in passages:
        by_article[p.article] += 1
    valid_ids, n_articles = {p.id for p in passages}, article_count()
    qs = {q["qid"]: q for q in load_questions()}
    for path in sorted(RAW.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        for r in rows:
            r["score"] = score_item(qs[r["qid"]], r["parsed"], r["retrieved"], valid_ids, n_articles)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"rescored {path.name}: {len(rows)} rows")


def fmt(v, pct=True) -> str:
    if v is None:
        return "–"
    return f"{v * 100:.0f}%" if pct else f"{v:,.0f}"


def cmd_report(args) -> None:
    runs = {}
    for p in sorted(RAW.glob("*.jsonl")):
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        runs[p.stem] = (rows, summarize(rows))
    (ROOT / "results" / "summary.json").write_text(json.dumps({k: v[1] for k, v in runs.items()}, indent=2))
    cols = [("accuracy_answerable", "Accuracy"), ("accuracy_penalty", "Penalty"), ("accuracy_lookup", "Lookup"),
            ("accuracy_armenian", "Armenian"), ("hallucination_answerable", "Wrong but confident"),
            ("handles_unanswerable", "Handles unanswerable"), ("cites_gold_passage", "Cites right clause"),
            ("grounded", "Grounded (judge)"), ("invented_citation_rate", "Invented citations")]
    lines = ["| Run | " + " | ".join(c[1] for c in cols) + " | p50 / p95 latency | Cost per 100 Qs |",
             "|---" * (len(cols) + 3) + "|"]
    def order(name: str) -> tuple:
        model, _, setup = name.partition("__")
        steps = ["none", "bm25", "dense", "dense-bi", "hybrid-k", "hybrid-bi"]
        rank = next((i for i, st in enumerate(steps) if setup.startswith(st)), 99)
        return ("translate" in setup, rank, model)

    for name, (_, s) in sorted(runs.items(), key=lambda kv: order(kv[0])):
        lat = f"{(s['latency_p50_ms'] or 0) / 1000:.1f}s / {(s['latency_p95_ms'] or 0) / 1000:.1f}s"
        cost = f"${s['cost_per_100_usd']:.2f}" if s.get("cost_per_100_usd") is not None else "–"
        if (s.get("n_judged") or 0) < 10:  # too few cited answers to judge
            s = {**s, "grounded": None}
        lines.append(f"| `{name}` | " + " | ".join(fmt(s.get(k)) for k, _ in cols) + f" | {lat} | {cost} |")
    table = "\n".join(lines)
    out = ROOT / "results" / "table.md"
    out.write_text(table + "\n")
    print(table)


def main() -> None:
    ap = argparse.ArgumentParser(prog="legal_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retrieval")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--retriever", default="hybrid", choices=["none", "bm25", "dense", "dense-bi", "hybrid", "hybrid-bi"])
    r.add_argument("--k", type=int, default=8)
    r.add_argument("--judge")
    r.add_argument("--translate-query", action="store_true",
                   help="translate Armenian questions to English before retrieval")
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--limit", type=int)
    r.add_argument("--name")
    sub.add_parser("report")
    sub.add_parser("rescore")
    args = ap.parse_args()
    {"retrieval": cmd_retrieval, "run": cmd_run, "report": cmd_report, "rescore": cmd_rescore}[args.cmd](args)


if __name__ == "__main__":
    main()
