import unittest

from rag.evaluate import hit_at_k, mrr_at_k, recall_at_k


class RetrievalMetricTests(unittest.TestCase):
    # chunk links in ranked order; "a" appears twice (two chunks of one article)
    ranked = ["x", "a", "a", "y", "b", "c"]
    relevant = {"a", "b", "z"}

    def test_hit_at_k(self):
        self.assertEqual(hit_at_k(self.ranked, self.relevant, 1), 0.0)
        self.assertEqual(hit_at_k(self.ranked, self.relevant, 2), 1.0)

    def test_recall_counts_each_relevant_article_once(self):
        self.assertAlmostEqual(recall_at_k(self.ranked, self.relevant, 3), 1 / 3)
        self.assertAlmostEqual(recall_at_k(self.ranked, self.relevant, 5), 2 / 3)

    def test_mrr_uses_first_relevant_rank(self):
        self.assertAlmostEqual(mrr_at_k(self.ranked, self.relevant, 5), 1 / 2)
        self.assertEqual(mrr_at_k(self.ranked, self.relevant, 1), 0.0)

    def test_empty_relevant_set_scores_zero(self):
        self.assertEqual(recall_at_k(self.ranked, set(), 5), 0.0)


if __name__ == "__main__":
    unittest.main()
