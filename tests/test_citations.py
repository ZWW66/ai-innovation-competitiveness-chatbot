import unittest

from langchain_core.documents import Document

from crew.citations import NO_CITATION_NOTE, normalize_url, validate_citations


class NormalizeUrlTests(unittest.TestCase):
    def test_lowercases_domain_and_strips_trailing_slash(self):
        self.assertEqual(normalize_url("HTTPS://News.Example.COM/Path/"), "https://news.example.com/Path")

    def test_keeps_path_case_and_query(self):
        self.assertEqual(normalize_url("https://a.com/A?id=X"), "https://a.com/A?id=X")


class ValidateCitationsTests(unittest.TestCase):
    retrieved = ["https://news.example.com/chips/"]

    def test_keeps_retrieved_link_even_with_different_case_and_slash(self):
        answer = "Export rules tightened [Reuters](https://NEWS.example.com/chips)."
        report = validate_citations(answer, self.retrieved)
        self.assertEqual(report.text, answer)
        self.assertEqual(report.removed, [])

    def test_removes_unretrieved_url_but_keeps_text_and_adds_note(self):
        answer = "Claim A [Real](https://news.example.com/chips). Claim B [Fake](https://made.up/x)."
        report = validate_citations(answer, self.retrieved)
        self.assertIn("[Real](https://news.example.com/chips)", report.text)
        self.assertIn("Claim B Fake.", report.text)
        self.assertNotIn("made.up", report.text)
        self.assertEqual(report.removed, ["https://made.up/x"])
        self.assertIn("removed 1 link(s)", report.text.splitlines()[-1])

    def test_answer_without_links_gets_note(self):
        report = validate_citations("No sources here.", self.retrieved)
        self.assertTrue(report.text.endswith(NO_CITATION_NOTE))

    def test_nothing_retrieved_means_every_link_is_removed(self):
        report = validate_citations("[x](https://a.com)", [])
        self.assertEqual(report.removed, ["https://a.com"])


class RetrievedLinkTrackingTests(unittest.TestCase):
    def test_retrieve_docs_records_links_and_reset_clears_them(self):
        from crew import tools

        class FakeRetriever:
            def invoke(self, query):
                return [
                    Document(page_content="a", metadata={"link": "https://a.com/1"}),
                    Document(page_content="b", metadata={}),  # no link -> ignored
                ]

        original = tools._retriever
        tools._retriever = FakeRetriever()
        try:
            tools.reset_retrieval_state()
            tools._retrieve_docs("q")
            self.assertEqual(tools.get_retrieved_links(), {"https://a.com/1"})
            tools.reset_retrieval_state()
            self.assertEqual(tools.get_retrieved_links(), set())
        finally:
            tools._retriever = original

    def test_same_query_is_retrieved_once_until_reset(self):
        from crew import tools

        class CountingRetriever:
            calls = 0

            def invoke(self, query):
                CountingRetriever.calls += 1
                return [Document(page_content="a", metadata={"link": "https://a.com/1"})]

        original = tools._retriever
        tools._retriever = CountingRetriever()
        try:
            tools.reset_retrieval_state()
            tools._retrieve_docs("chip export controls")
            tools._retrieve_docs("  chip   export controls ")  # whitespace differs only
            self.assertEqual(CountingRetriever.calls, 1)
            tools._retrieve_docs("another question")
            self.assertEqual(CountingRetriever.calls, 2)
            tools.reset_retrieval_state()
            tools._retrieve_docs("chip export controls")
            self.assertEqual(CountingRetriever.calls, 3)
        finally:
            tools._retriever = original
            tools.reset_retrieval_state()


if __name__ == "__main__":
    unittest.main()
