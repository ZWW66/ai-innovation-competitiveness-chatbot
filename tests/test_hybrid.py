import unittest

from langchain_core.documents import Document

from rag.hybrid import HybridRetriever, reciprocal_rank_fusion


def doc(text, link=""):
    return Document(page_content=text, metadata={"link": link})


class RRFTests(unittest.TestCase):
    def test_scores_follow_formula_and_merge_duplicates(self):
        a, b, c = doc("a", "u/a"), doc("b", "u/b"), doc("c", "u/c")
        # a is rank 1 in list 1 and rank 2 in list 2; b rank 2 only; c rank 1 only
        fused = reciprocal_rank_fusion([[a, b], [c, doc("a", "u/a")]], k=60)
        scores = {d.page_content: s for d, s in fused}
        self.assertAlmostEqual(scores["a"], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(scores["b"], 1 / 62)
        self.assertAlmostEqual(scores["c"], 1 / 61)
        self.assertEqual([d.page_content for d, _ in fused], ["a", "c", "b"])
        self.assertEqual(len(fused), 3)

    def test_uses_rank_not_raw_score_scale(self):
        # Document order alone decides; there is no score input at all.
        fused = reciprocal_rank_fusion([[doc("x")], [doc("y")]], k=60)
        self.assertAlmostEqual(fused[0][1], fused[1][1])


CORPUS = [
    ("nvidia h100 export controls china", "https://n.com/export"),
    ("openai releases new model", "https://n.com/model"),
    ("tsmc fab investment arizona", "https://n.com/tsmc"),
    ("ai regulation in the eu", "https://n.com/eu"),
]


class FakeVectorDB:
    """Mimics the two Chroma calls HybridRetriever makes."""

    def __init__(self, vector_order):
        self.vector_order = vector_order
        self.requested_k = None

    def get(self, include):
        return {
            "documents": [text for text, _ in CORPUS],
            "metadatas": [{"link": link} for _, link in CORPUS],
        }

    def similarity_search(self, query, k):
        self.requested_k = k
        return [doc(*CORPUS[i]) for i in self.vector_order][:k]


class KeywordReranker:
    """Higher score when the passage contains the word 'tsmc'."""

    def predict(self, pairs):
        return [1.0 if "tsmc" in text else 0.0 for _, text in pairs]


class BrokenReranker:
    def predict(self, pairs):
        raise RuntimeError("model crashed")


class HybridRetrieverTests(unittest.TestCase):
    def test_bm25_finds_keyword_match_missed_by_vectors(self):
        vectordb = FakeVectorDB(vector_order=[1, 3])  # vectors never return the export chunk
        retriever = HybridRetriever(vectordb, reranker=None, k=5, candidate_k=20)
        links = [d.metadata["link"] for d in retriever.invoke("h100 export")]
        self.assertIn("https://n.com/export", links)
        self.assertEqual(vectordb.requested_k, 20)

    def test_reranker_decides_final_order(self):
        retriever = HybridRetriever(FakeVectorDB([0, 1, 2]), reranker=KeywordReranker(), k=2)
        result = retriever.invoke("export model fab")
        self.assertEqual(result[0].metadata["link"], "https://n.com/tsmc")
        self.assertEqual(len(result), 2)

    def test_titles_are_matched_by_bm25_and_reranker_but_not_returned(self):
        class TitledDB(FakeVectorDB):
            def get(self, include):
                return {"documents": ["the deal closed on friday"],
                        "metadatas": [{"link": "u/w", "title": "Wonderful raises Series A"}]}

        class RecordingReranker:
            seen = []

            def predict(self, pairs):
                RecordingReranker.seen = [text for _, text in pairs]
                return [1.0] * len(pairs)

        retriever = HybridRetriever(TitledDB([]), reranker=RecordingReranker(), k=5)
        result = retriever.invoke("wonderful series")  # words only in the title
        self.assertEqual([d.page_content for d in result], ["the deal closed on friday"])
        self.assertEqual(RecordingReranker.seen, ["Wonderful raises Series A. the deal closed on friday"])
        no_titles = HybridRetriever(TitledDB([]), reranker=None, k=5, use_titles=False)
        self.assertEqual(no_titles.invoke("wonderful series"), [])

    def test_dedupe_keeps_best_chunk_per_article_and_backfills(self):
        retriever = HybridRetriever(FakeVectorDB([0]), reranker=None, k=3)
        ranked = [doc("a1", "u/a"), doc("a2", "u/a"), doc("b1", "u/b"), doc("a3", "u/a")]
        self.assertEqual([d.page_content for d in retriever._select_top_k(ranked)], ["a1", "b1", "a2"])
        retriever.dedupe_articles = False
        self.assertEqual([d.page_content for d in retriever._select_top_k(ranked)], ["a1", "a2", "b1"])

    def test_broken_reranker_falls_back_to_rrf_order(self):
        vectordb = FakeVectorDB([1, 0])
        with self.assertLogs("rag.hybrid", level="ERROR"):
            result = HybridRetriever(vectordb, reranker=BrokenReranker(), k=5).invoke("openai model")
        # "openai model" chunk is rank 1 in both lists -> first after RRF
        self.assertEqual(result[0].metadata["link"], "https://n.com/model")


if __name__ == "__main__":
    unittest.main()
