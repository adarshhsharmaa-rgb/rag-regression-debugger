import math
import unittest
from copy import deepcopy

from ragdebug.pipeline import run, validate_pipeline


def snapshot(*documents):
    return {
        "corpus": [
            {"id": str(i), "title": title, "text": text}
            for i, (title, text) in enumerate(documents)
        ],
        "chunking": {"size": 80, "overlap": 10},
        "embedding": {"mode": "concept"},
        "retrieval": {"mode": "hybrid", "k": 5},
        "reranking": {"mode": "relevance", "keep": 1},
        "generation": {"mode": "first"},
    }


class PipelineTests(unittest.TestCase):
    def test_chunk_overlap_ends_at_last_word_and_keeps_original_spacing(self):
        pipeline = snapshot(("Limits", "One   two\nthree four five six seven."))
        pipeline["chunking"] = {"size": 4, "overlap": 1}
        trace = run("Limits", pipeline)
        self.assertEqual(
            [(c["id"], c["text"]) for c in trace["chunks"]],
            [("0:0", "One   two\nthree four"), ("0:1", "four five six seven.")],
        )

    def test_bm25_uses_document_frequency_and_length(self):
        pipeline = snapshot(("Red", "red"), ("Blue", "blue blue blue"))
        pipeline["retrieval"]["mode"] = "bm25"
        hits = run("red", pipeline)["retrieved"]
        self.assertEqual(len(hits), 1)
        expected = math.log(2) * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 2 / 3))
        self.assertAlmostEqual(hits[0]["score"], expected)

    def test_aliases_change_only_the_vector_branch(self):
        pipeline = snapshot(("Max", "workers"))
        pipeline["retrieval"]["mode"] = "vector"
        trace = run("Limit", pipeline)
        self.assertAlmostEqual(trace["retrieved"][0]["score"], 1 / math.sqrt(2))
        pipeline["embedding"]["mode"] = "literal"
        self.assertFalse(run("Limit", pipeline)["retrieved"])
        pipeline["embedding"]["mode"] = "concept"
        pipeline["retrieval"]["mode"] = "bm25"
        self.assertFalse(run("Limit", pipeline)["retrieved"])

    def test_hybrid_fuses_positive_ranks_and_preserves_ties(self):
        pipeline = snapshot(("Limit", "workers"), ("Limit", "workers"), ("Max", "workers"))
        hits = run("limit", pipeline)["retrieved"]
        self.assertEqual([h["doc_id"] for h in hits], ["0", "1", "2"])
        for hit, score in zip(hits, (2 / 61, 2 / 62, 1 / 63)):
            self.assertAlmostEqual(hit["score"], score)

    def test_reranking_changes_context_without_mutating_trace_or_snapshot(self):
        pipeline = snapshot(
            ("Guide", "Pro export."),
            ("Pro export", "Use the nightly job. Check completion in the morning."),
        )
        original = deepcopy(pipeline)
        trace = run("Pro export", pipeline)
        self.assertEqual(pipeline, original)
        self.assertEqual(trace, run("Pro export", pipeline))
        self.assertEqual([h["doc_id"] for h in trace["retrieved"]], ["0", "1"])
        self.assertEqual([h["doc_id"] for h in trace["ranked"]], ["1"])
        self.assertEqual(trace["answer"], "Use the nightly job.")
        self.assertEqual(trace["citation"], "1")
        pipeline["retrieval"]["k"] = 1
        self.assertEqual(run("Pro export", pipeline)["citation"], "0")

    def test_generation_selects_the_first_sentence_of_the_selected_passage(self):
        pipeline = snapshot(("Price", "€7.50! More."), ("Price", "€8.50? Yes."))
        pipeline["reranking"] = {"mode": "passthrough", "keep": 2}
        self.assertEqual(run("price", pipeline)["answer"], "€7.50!")
        pipeline["generation"]["mode"] = "last"
        self.assertEqual(run("price", pipeline)["answer"], "€8.50?")
        pipeline["reranking"]["mode"] = "reverse"
        self.assertEqual(run("price", pipeline)["answer"], "€7.50!")

    def test_empty_corpus_or_no_evidence_abstains(self):
        for pipeline, query in [
            (snapshot(), "expiry"),
            (snapshot(("Users", "No fees.")), "expiry"),
            (snapshot(("Users", "No fees.")), "What is it?"),
            (snapshot(("It", "the"), ("?", "!")), "expiry"),
        ]:
            trace = run(query, pipeline)
            self.assertEqual(trace["retrieved"], [])
            self.assertEqual(trace["ranked"], [])
            self.assertEqual(trace["answer"], "")
            self.assertIsNone(trace["citation"])

    def test_rejects_invalid_or_unexpected_fields(self):
        for stage, replacement in (
            ("corpus", "url"),
            ("corpus", [None]),
            ("corpus", [{"id": "1", "title": "T", "text": " "}]),
            ("extra", {}),
            ("chunking", {"size": 3, "overlap": 3}),
            ("chunking", {"size": 1, "overlap": False}),
            ("embedding", {"mode": ["literal"]}),
            ("retrieval", {"mode": "bm25", "k": 51}),
            ("reranking", {"mode": "reverse", "keep": 0}),
            ("generation", {"mode": "first", "answer": "injected"}),
        ):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                validate_pipeline({**snapshot(), stage: replacement})
        for question in ("", " ", None, "x" * 2049, "\ud800"):
            with self.assertRaises(ValueError):
                run(question, snapshot())

    def test_rejects_duplicate_documents_and_excessive_expansion(self):
        duplicate = snapshot(("One", "text"))
        duplicate["corpus"] *= 2
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_pipeline(duplicate)
        with self.assertRaisesRegex(ValueError, "50,000"):
            validate_pipeline(snapshot(("Title", "x" * 50_000)))
        with self.assertRaisesRegex(ValueError, "200"):
            validate_pipeline(snapshot(*[("Title", "Text")] * 201))
        expanded = snapshot(("One", "word " * 500))
        expanded["chunking"] = {"size": 200, "overlap": 199}
        validate_pipeline(expanded)
        expanded["corpus"][0]["text"] *= 2
        with self.assertRaisesRegex(ValueError, "expanded"):
            validate_pipeline(expanded)
