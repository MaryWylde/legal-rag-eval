import json
import unittest
from pathlib import Path

from legal_eval.answer import normalize_citation, parse_response
from legal_eval.corpus import article_count, load_passages
from legal_eval.metrics import retrieval_metrics, score_item, summarize
from legal_eval.retrieve import BM25, tokenize

PASSAGES = load_passages()
VALID = {p.id for p in PASSAGES}
N = article_count()
PENALTY_Q = {"qid": "q1", "type": "penalty", "gold_article": 178, "gold_passage": "178(2)",
             "gold_min_years": 2, "gold_max_years": 5}


def parsed(**kw):
    base = {"format_error": False, "answer": "", "citations": [], "article": None,
            "prison_min_years": None, "prison_max_years": None, "abstain": False}
    return {**base, **kw}


class Corpus(unittest.TestCase):
    def test_ids_unique_and_complete(self):
        self.assertEqual(len(VALID), len(PASSAGES))
        self.assertEqual({p.article for p in PASSAGES}, set(range(1, 553)))

    def test_dataset_gold_exists(self):
        path = Path(__file__).resolve().parent.parent / "datasets" / "questions.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            q = json.loads(line)
            if q.get("gold_passage"):
                self.assertIn(q["gold_passage"], VALID, q["qid"])
            if q["type"] != "unanswerable":
                self.assertNotRegex(q["question"], rf"\b{q['gold_article']}\b", q["qid"])


class Parsing(unittest.TestCase):
    def test_normalize_citation(self):
        for raw, want in [("178(2)", "178(2)"), ("[178(2)]", "178(2)"), ("Article 178, part 2", "178(2)"),
                          ("Art. 178", "178"), ("178 ( 2 )", "178(2)")]:
            self.assertEqual(normalize_citation(raw), want, raw)

    def test_parse_json_inside_prose(self):
        p = parse_response('Sure:\n```json\n{"answer":"x","citations":["12(1)"],"article":"12",'
                           '"prison_min_years":"2","prison_max_years":5,"abstain":false}\n```')
        self.assertFalse(p["format_error"])
        self.assertEqual((p["article"], p["prison_min_years"], p["citations"]), (12, 2, ["12(1)"]))

    def test_parse_garbage_is_format_error(self):
        self.assertTrue(parse_response("I cannot help with that.")["format_error"])


class Scoring(unittest.TestCase):
    def test_correct_penalty(self):
        s = score_item(PENALTY_Q, parsed(citations=["178(2)"], prison_min_years=2, prison_max_years=5),
                       ["178(2)", "178(1)"], VALID, N)
        self.assertTrue(s["correct"] and s["cites_gold_passage"] and s["gold_in_context"])
        self.assertFalse(s["hallucinated"])
        self.assertEqual((s["invented_citations"], s["out_of_context_citations"]), (0, 0))

    def test_wrong_range_is_hallucination(self):
        s = score_item(PENALTY_Q, parsed(citations=["178(1)"], prison_min_years=1, prison_max_years=3), None, VALID, N)
        self.assertFalse(s["correct"])
        self.assertTrue(s["hallucinated"])
        self.assertFalse(s["cites_gold_passage"])

    def test_translation_conflict_accepts_either_range(self):
        q = {**PENALTY_Q, "source_conflict": True, "gold_alt_ranges": [[2, 4]]}
        for lo, hi, ok in [(2, 5, True), (2, 4, True), (3, 6, False)]:
            s = score_item(q, parsed(prison_min_years=lo, prison_max_years=hi), None, VALID, N)
            self.assertEqual(s["correct"], ok, (lo, hi))

    def test_abstaining_is_not_hallucination(self):
        s = score_item(PENALTY_Q, parsed(abstain=True), None, VALID, N)
        self.assertFalse(s["correct"] or s["hallucinated"])

    def test_invented_and_out_of_context_citations(self):
        s = score_item(PENALTY_Q, parsed(citations=["999(1)", "178(9)", "12(1)", "178"]), ["178(2)"], VALID, N)
        self.assertEqual(s["invented_citations"], 2)       # 999(1) and 178(9) do not exist
        self.assertEqual(s["out_of_context_citations"], 3)  # whole-article "178" counts as in context

    def test_unanswerable(self):
        q = {"qid": "u", "type": "unanswerable"}
        self.assertTrue(score_item(q, parsed(abstain=True), None, VALID, N)["correct"])
        self.assertTrue(score_item(q, parsed(article=5), None, VALID, N)["hallucinated"])

    def test_false_premise_rejection_counts_as_correct(self):
        q = {"qid": "u", "type": "unanswerable", "subtype": "false_premise"}
        ok = parsed(answer="Adultery is not a criminal offence under the Code.")
        bad = parsed(answer="Adultery is punished by up to 2 years.", prison_max_years=2)
        self.assertTrue(score_item(q, ok, None, VALID, N)["correct"])
        self.assertFalse(score_item(q, bad, None, VALID, N)["correct"])
        # Out-of-scope questions still require an explicit abstain.
        self.assertFalse(score_item({**q, "subtype": "out_of_scope"}, ok, None, VALID, N)["correct"])

    def test_summary_rates(self):
        rows = [{"type": "penalty", "score": {"correct": c, "hallucinated": not c, "abstained": False,
                                              "format_error": False, "n_citations": 0, "invented_citations": 0}}
                for c in (True, True, False, True)]
        s = summarize(rows)
        self.assertEqual((s["accuracy_penalty"], s["hallucination_answerable"]), (0.75, 0.25))


class Retrieval(unittest.TestCase):
    def test_tokenize_stems_and_drops_stopwords(self):
        self.assertEqual(tokenize("The stealing of weapons"), ["steal", "weapon"])

    def test_bm25_finds_obvious_article(self):
        hits = [p.article for p, _ in BM25(PASSAGES).search("bribe accepted by a public official", 5)]
        self.assertTrue({435, 436, 437} & set(hits), hits)

    def test_retrieval_metrics(self):
        qs = [PENALTY_Q]
        m = retrieval_metrics({"q1": ["1(1)", "178(1)", "178(2)"]}, qs)
        self.assertEqual((m["all_hit@1"], m["all_hit@5"], m["all_mrr@10"]), (0.0, 1.0, 0.5))
        self.assertEqual(m["all_passage_hit@5"], 1.0)


if __name__ == "__main__":
    unittest.main()
