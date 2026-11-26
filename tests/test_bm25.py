import math
import unittest

from rag.bm25 import BM25, tokenize


class BM25Tests(unittest.TestCase):
    def setUp(self):
        # lengths 2, 3, 1 -> avgdl = 2
        self.bm25 = BM25(["apple banana", "apple apple cherry", "durian"])

    def test_tokenize_lowercases_and_splits_punctuation(self):
        self.assertEqual(tokenize("Nvidia's H100, GPUs!"), ["nvidia", "s", "h100", "gpus"])

    def test_idf_matches_formula(self):
        # df(apple) = 2, N = 3 -> log(1 + 1.5 / 2.5)
        self.assertAlmostEqual(self.bm25.idf["apple"], math.log(1.6))
        # rarer term gets a larger IDF
        self.assertGreater(self.bm25.idf["cherry"], self.bm25.idf["apple"])

    def test_score_matches_hand_computation(self):
        idf = math.log(1.6)
        # doc 0: tf=1, |d|=avgdl -> length_norm = 1
        self.assertAlmostEqual(self.bm25.score("apple", 0), idf * 1 * 2.5 / (1 + 1.5 * 1.0))
        # doc 1: tf=2, length_norm = 0.25 + 0.75 * 3/2 = 1.375
        self.assertAlmostEqual(self.bm25.score("apple", 1), idf * 2 * 2.5 / (2 + 1.5 * 1.375))

    def test_repeated_query_term_counts_once(self):
        self.assertAlmostEqual(self.bm25.score("apple apple", 0), self.bm25.score("apple", 0))

    def test_unknown_terms_score_zero_and_are_excluded_from_top_n(self):
        self.assertEqual(self.bm25.score("quantum", 0), 0.0)
        self.assertEqual(self.bm25.top_n("quantum", 5), [])

    def test_top_n_orders_by_score(self):
        ranked = [index for index, _ in self.bm25.top_n("apple cherry", 5)]
        self.assertEqual(ranked, [1, 0])


if __name__ == "__main__":
    unittest.main()
