"""Load the Criminal Code and split it into citable passages.

One passage = one numbered clause of one article ("Article 178(2)").
That is the unit we retrieve, cite and score against.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "articles.json"


@dataclass(frozen=True)
class Passage:
    id: str            # "178(2)"; "178" when the article has a single unnumbered clause
    article: int
    clause: str | None  # "2" or None
    title: str
    text: str          # English text
    text_hy: str       # Armenian text

    def render(self) -> str:
        return f"[{self.id}] Article {self.article}. {self.title}\n{self.text}"


def clause_number(marker: str | None) -> str | None:
    if not marker:
        return None
    m = re.match(r"\s*(\d+)", marker)
    return m.group(1) if m else None


def passage_id(article: int, clause: str | None) -> str:
    return f"{article}({clause})" if clause else str(article)


def load_articles(path: Path = DATA) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_passages(path: Path = DATA) -> list[Passage]:
    out: list[Passage] = []
    for art in load_articles(path):
        title = art["title"]["en"] or art["title"]["hy"]
        provisions = art["provisions"]
        for prov in provisions:
            clause = clause_number(prov.get("marker")) if len(provisions) > 1 else None
            en = prov["text"]["en"] or ""
            hy = prov["text"]["hy"] or ""
            if not en and not hy:
                continue
            out.append(Passage(
                id=passage_id(art["number"], clause),
                article=art["number"],
                clause=clause,
                title=title,
                text=en or hy,
                text_hy=hy,
            ))
    return out


def article_count(path: Path = DATA) -> int:
    return len(load_articles(path))
