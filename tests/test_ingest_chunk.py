import unittest

from rag.ingest import _chunk, _default_tokenizer


class OneTokenPerWord:
    """Fake tokenizer: each word is one token, except words over 10 chars are one token per char."""

    def tokenize(self, word):
        return list(word) if len(word) > 10 else [word]


class ChunkWithFakeTokenizerTests(unittest.TestCase):
    tok = OneTokenPerWord()

    def test_empty_or_blank_input_returns_empty_list(self):
        for text in ("", "   \n\t ", None):
            self.assertEqual(_chunk(text, 5, 2, tokenizer=self.tok), [])

    def test_short_text_is_one_chunk_with_whitespace_normalized(self):
        self.assertEqual(_chunk("a  b\n c", 5, 2, tokenizer=self.tok), ["a b c"])

    def test_long_text_chunks_overlap_by_whole_words(self):
        words = [f"w{i}" for i in range(12)]
        chunks = _chunk(" ".join(words), 5, 2, tokenizer=self.tok)
        self.assertEqual(chunks, ["w0 w1 w2 w3 w4", "w3 w4 w5 w6 w7", "w6 w7 w8 w9 w10", "w9 w10 w11"])
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertEqual(prev.split()[-2:], nxt.split()[:2])

    def test_every_chunk_respects_the_token_limit(self):
        text = "short " * 30 + "x" * 23 + " tail words here"  # one 23-token 'word'
        for chunk in _chunk(text, 6, 2, tokenizer=self.tok):
            self.assertLessEqual(sum(len(self.tok.tokenize(w)) for w in chunk.split()), 6)

    def test_no_overlap_still_makes_progress(self):
        chunks = _chunk("a b c d e f g", 3, 0, tokenizer=self.tok)
        self.assertEqual(chunks, ["a b c", "d e f", "g"])


class ChunkWithMiniLMTokenizerTests(unittest.TestCase):
    """Uses the real all-MiniLM-L6-v2 tokenizer (cached locally after the first download)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = _default_tokenizer()

    def test_chunks_fit_minilm_256_token_input_with_special_tokens(self):
        text = (
            "Export controls on advanced AI chips reshape global competitiveness. " * 60
            + "https://example.com/" + "very-long-path-segment-" * 40
            + " 中文文本没有空格会被拆成很多个字符级别的词元" * 20
        )
        chunks = _chunk(text, 250, 40, tokenizer=self.tok)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(self.tok(chunk)["input_ids"]), 256)

    def test_real_tokenizer_overlap_is_about_40_tokens(self):
        text = " ".join(f"token{i}" for i in range(400))
        chunks = _chunk(text, 250, 40, tokenizer=self.tok)
        shared = set(chunks[0].split()) & set(chunks[1].split())
        shared_tokens = sum(len(self.tok.tokenize(w)) for w in shared)
        self.assertGreater(shared_tokens, 0)
        self.assertLessEqual(shared_tokens, 40)


if __name__ == "__main__":
    unittest.main()
