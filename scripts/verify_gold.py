"""Cross-check every penalty label against both language versions of the clause.

Gold ranges come from the structured data in data/articles.json. This script reads the prison
range straight from the English text and from the official Armenian text and compares all three.

Finding: the English translation sometimes disagrees with the official Armenian text
(e.g. 275(3): Armenian "two to five years", English "two to four years"). The system under test
reads English passages, so for these clauses either answer is accepted and the item is flagged
with "source_conflict". The Armenian text is treated as authoritative for the main gold label.

Usage: python3 scripts/verify_gold.py [--write] [--all]
  --all   audit every clause in the Code, not just the ones in the dataset
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from legal_eval.corpus import clause_number, load_articles, load_passages  # noqa: E402

EN = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                  "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
EN_NUM = r"(\d+|" + "|".join(EN) + r")"
EN_RANGE = re.compile(rf"imprisonment\s+for\s+(?:a|the)\s+term\s+of\s+{EN_NUM}\s+to\s+{EN_NUM}\s+years", re.I)

HY = {"մեկ": 1, "երկու": 2, "երեք": 3, "չորս": 4, "հինգ": 5, "վեց": 6, "յոթ": 7, "ութ": 8, "ինը": 9, "ին": 9,
      "տաս": 10, "տասը": 10, "տասնմեկ": 11, "տասներկու": 12, "տասներեք": 13, "տասնչորս": 14, "տասնհինգ": 15,
      "տասնվեց": 16, "տասնյոթ": 17, "տասնութ": 18, "տասնինը": 19, "քսան": 20}
HY_WORD = r"([ա-և]+)"
# "ազատազրկմամբ՝ երկուսից հինգ տարի ժամկետով" = imprisonment for a term of two to five years
HY_RANGE = re.compile(rf"ազատազրկմամբ\s*[՝`']?\s*{HY_WORD}\s+{HY_WORD}\s+տարի")


def hy_int(word: str) -> int | None:
    w = word[:-2] if word.endswith("ից") else word
    if w.endswith("ս") and w[:-1] in HY:  # երկուսից -> երկու
        w = w[:-1]
    return HY.get(w)


def en_ranges(text: str) -> list[tuple[int, int]]:
    return [(int(a) if a.isdigit() else EN[a.lower()], int(b) if b.isdigit() else EN[b.lower()])
            for a, b in EN_RANGE.findall(text)]


def hy_ranges(text: str) -> list[tuple[int, int]]:
    out = []
    for a, b in HY_RANGE.findall(text):
        lo, hi = hy_int(a), hy_int(b)
        if lo and hi:
            out.append((lo, hi))
    return out


def audit_all() -> None:
    rows = []
    for art in load_articles():
        provs = {clause_number(p["marker"]): p for p in art["provisions"]}
        for pen in art["penalties"]:
            c = clause_number(pen["clause"])
            if pen["type"] != "prison" or c not in provs or not (pen["minYears"] and pen["maxYears"]):
                continue
            en, hy = en_ranges(provs[c]["text"]["en"] or ""), hy_ranges(provs[c]["text"]["hy"] or "")
            data = (pen["minYears"], pen["maxYears"])
            if len(en) == 1 and len(hy) == 1 and not (data == en[0] == hy[0]):
                rows.append((f'{art["number"]}({c})', data, en[0], hy[0]))
    print(f"{len(rows)} clauses where data / English / Armenian disagree (data, English, Armenian):")
    for r in rows:
        print(" ", *r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        audit_all()
        return
    passages = {p.id: p for p in load_passages()}
    path = ROOT / "datasets" / "questions.jsonl"
    qs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    report = {"agree": 0, "conflict": [], "unreadable": []}
    for q in qs:
        if q["type"] not in ("penalty", "armenian"):
            continue
        q.pop("gold_alt_ranges", None)
        q.pop("source_conflict", None)
        p = passages[q["gold_passage"]]
        data = (q["gold_min_years"], q["gold_max_years"])
        en, hy = en_ranges(p.text), hy_ranges(p.text_hy)
        if len(en) != 1 or len(hy) != 1:
            report["unreadable"].append((q["qid"], p.id, data, en, hy))
            continue
        gold = hy[0]  # official text wins
        q["gold_min_years"], q["gold_max_years"] = gold
        if data == en[0] == hy[0]:
            report["agree"] += 1
            q["label_check"] = "data, English and Armenian text agree"
        else:
            q["source_conflict"] = True
            q["gold_alt_ranges"] = [list(r) for r in sorted({data, en[0]} - {gold})]
            q["label_check"] = f"data {list(data)}, English {list(en[0])}, Armenian {list(hy[0])}"
            report["conflict"].append((q["qid"], p.id, q["label_check"]))
    print(f"agree: {report['agree']}")
    print(f"conflict ({len(report['conflict'])}):", *report["conflict"], sep="\n  ")
    print(f"unreadable ({len(report['unreadable'])}):", *report["unreadable"], sep="\n  ")
    if args.write:
        path.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")


if __name__ == "__main__":
    main()
