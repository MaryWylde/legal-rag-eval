# legal-rag-eval

An evaluation harness for question answering over a real legal corpus: the 2022 Criminal Code of the Republic of Armenia (552 articles, 1,569 clauses, English and Armenian).

It measures what matters when an AI answers legal questions:

- **Accuracy.** Did it give the right prison term or the right article?
- **Citation grounding.** Does it cite the right clause, and does that clause actually say what the answer claims?
- **Hallucination.** How often does it answer confidently and get it wrong? Does it refuse questions the Code can't answer?
- **Retrieval quality, latency and cost** for each setup.

Everything is plain Python (standard library only) and can be re-run with one command.

## Results

170 questions, 7 setups. Answers come from Claude Haiku and Sonnet; Claude Sonnet is the grounding judge. Full per-question output is in `results/raw/`.

| Setup | Accuracy | Penalty | Lookup | Armenian | Wrong but confident | Handles unanswerable | Cites right clause | Grounded (judge) | Invented citations | p50 / p95 latency | Cost per 100 Qs* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Haiku, no documents | 0% | 0% | 0% | 0% | 3% | 100% | – | – | 0% | 2.8s / 4.3s | $0.12 |
| Sonnet, no documents | 10% | 14% | 0% | 13% | **52%** | 100% | 0% | 0% | 0% | 4.9s / 7.0s | $2.33 |
| Haiku + BM25 | 73% | 83% | 82% | 37% | 6% | 100% | 88% | 90% | 0% | 2.3s / 4.7s | $0.15 |
| Haiku + embeddings | 75% | 96% | 95% | 0% | 1% | 100% | 100% | 90% | 0% | 2.4s / 4.3s | $0.15 |
| Haiku + hybrid | 82% | 97% | 95% | 30% | 3% | 100% | 96% | 90% | 0% | 2.4s / 4.7s | $0.15 |
| **Haiku + bilingual hybrid + query translation** | **96%** | 97% | 95% | **97%** | 1% | 100% | 100% | 91% | 0% | 2.5s / 5.5s | $0.07 |
| Sonnet + bilingual hybrid + query translation | 95% | 97% | 98% | 87% | 2% | 100% | 99% | 87% | 0% | 1.8s / 3.7s | $3.05 |

*Cost is list price as reported by the `claude` CLI, including its prompt-caching effects, so treat it as a rough ratio (Sonnet ≈ 20× Haiku), not an invoice.

**Retrieval only** (no answer model; is the right article in the top k?):

| Retriever | Top-1 | Top-5 | Top-10 | MRR@10 | Right clause in top 5 | Armenian questions, top-10 |
|---|---|---|---|---|---|---|
| BM25 | 54% | 79% | 84% | 0.64 | 67% | 67% |
| Embeddings (English text) | 59% | 72% | 75% | 0.65 | 65% | 0% |
| Embeddings (English + Armenian text) | 59% | 73% | 80% | 0.66 | 65% | 23% |
| Hybrid (BM25 + embeddings, RRF) | 58% | 84% | 92% | 0.69 | 70% | 67% |
| Hybrid, bilingual | 61% | 84% | 91% | 0.71 | 70% | 60% |
| Hybrid, bilingual + translated query | 75% | 94% | 99% | 0.83 | 91% | 100% |

## What I learned

1. **Without documents, a bigger model guesses more.** Haiku refused 97% of questions it couldn't look up. Sonnet answered with confidence and was wrong 52% of the time. Every one of its few citations from memory failed the grounding check. So "use a bigger model" doesn't fix hallucination; grounding does.
2. **Embeddings are close to random for Armenian.** `text-embedding-3-small` put the right article in the top 10 for 0 of 30 Armenian questions, against 97% for the English penalty questions they were translated from. Embedding the Armenian text as well only reached 23%. The fix that worked was translating the question into English before searching: Armenian accuracy went from 30% to 97%, at the cost of one short extra model call.
3. **Hybrid search beats either method alone.** BM25 catches exact legal terms, and embeddings catch paraphrases. Combining them lifted top-10 recall from 75–84% to 92%.
4. **The eval found errors in the source.** In 10 clauses the English translation gives a different prison term from the official Armenian text. For example, 275(3) says "two to four years" in English and "two to five" in Armenian. A model reading the English is "right" by its source and wrong by the law. `scripts/verify_gold.py --all` lists all 10. In scoring, the Armenian text is the main answer key and the English range is also accepted.
5. **Grounded is not the same as correct.** The judge agrees with the deterministic labels most of the time: 90% of correct answers were judged fully supported, and the rest were mostly "partial" because of an extra unsupported aside. But 9 wrong answers were judged "supported": the model cited a different clause and reported it faithfully. A grounding check alone would miss those, which is why accuracy is scored against gold labels, not by the judge.
6. **The question writer's own check missed the source errors.** When generating questions, the writer model confirmed for every clause that the prison range was in the text. It was wrong for the clauses above, and a 30-line regex over both languages caught it. Deterministic checks go first, and model checks are the backup.

## How it works

```
data/articles.json        the Code, structured (from the am-criminal-law project; texts from ARLIS)
datasets/questions.jsonl  170 questions with gold labels
legal_eval/
  corpus.py               clauses as citable passages, e.g. "178(2)"
  retrieve.py             BM25, embeddings (optionally bilingual), hybrid via reciprocal rank fusion
  answer.py               prompt + strict JSON reply: answer, citations, article, prison range, abstain
  metrics.py              deterministic scoring (no model involved)
  judge.py                LLM grounding judge; sees the real text of what was cited
  models.py               Anthropic API, OpenAI API or the local `claude` CLI
scripts/
  build_dataset.py        generates question wording; gold labels come from data
  verify_gold.py          checks every label against the English and Armenian text
  run_all.sh              runs every setup in the table (resumable)
tests/                    unit tests for parsing, scoring and retrieval
```

**The dataset** (`datasets/questions.jsonl`):

| Type | Count | Gold label | Example |
|---|---|---|---|
| penalty | 70 | prison range of one clause | "A criminal organization trafficks a child… How many years in prison can the offender get?" |
| lookup | 40 | article number | "Which provision covers spreading untrue information about terrorism…?" |
| armenian | 30 | same as penalty, asked in Armenian | "Անձը պղծում է դիակը… Ի՞նչ ազատազրկում է նախատեսված դրա համար:" |
| unanswerable | 30 | abstain | out of scope (VAT rate), other countries' law, false premises (death penalty), non-existent articles (Art. 610), facts not in the text (conviction statistics) |

A model writes only the *wording* of each question, never the answer. The gold prison ranges and article numbers come from the structured data and are re-checked against both language versions of the text. Questions never contain the article number.

**Scoring.** A penalty answer is correct only if both the minimum and maximum years match. "Wrong but confident" means the model answered instead of abstaining and got it wrong. For a false-premise question, explicitly rejecting the premise ("adultery is not a crime under the Code") counts as handling it. An "invented" citation is one pointing at an article or clause that doesn't exist. "Grounded" is the share of cited answers the judge rated fully supported by the cited text.

**Known limits.**
- 170 questions is small; differences of a few points are within noise.
- Two questions (q055, q133) are ambiguous: their wording also fits the neighbouring Article 402. I kept them rather than tune the dataset to the model.
- The judge (Sonnet) also judges Sonnet's own answers, so self-preference is possible.
- Latency is model time only, including the CLI's overhead.

## Run it

```bash
python3 -m unittest discover -s tests -t .           # tests, no keys needed
python3 -m legal_eval retrieval                       # retrieval metrics (needs OPENAI_API_KEY for embeddings)
python3 -m legal_eval run --model claude-cli:haiku --retriever hybrid-bi --translate-query --judge claude-cli:sonnet
python3 -m legal_eval report                          # results/table.md and results/summary.json
./scripts/run_all.sh                                  # every setup above
```

Models are given as `provider:model`: `anthropic:<model-id>` (ANTHROPIC_API_KEY), `openai:<model-id>` (OPENAI_API_KEY), or `claude-cli:<alias>` (uses a logged-in `claude` CLI). The results above used `claude-cli:haiku` and `claude-cli:sonnet`.

## Data and license

Legal texts are from the Armenian Legal Information System ([ARLIS](https://www.arlis.am)), via the structured dataset in [am-criminal-law](https://github.com/MaryWylde/am-criminal-law). This is not legal advice; for the authoritative text, consult ARLIS. Code is MIT licensed.
