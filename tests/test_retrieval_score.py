import unittest

from scripts.score_retrieval import classify, extract_final, score_text


class RetrievalScoreTests(unittest.TestCase):
    def test_positive_final(self) -> None:
        result = score_text("Reasoning...\nFinal answer: 7391", ["7391"], [])
        self.assertTrue(result["passed"])
        self.assertEqual(result["class"], "answer")
        self.assertEqual(result["final"], "7391")

    def test_wrong_final(self) -> None:
        result = score_text("Final answer: 7392", ["7391"], [])
        self.assertFalse(result["passed"])
        self.assertEqual(result["missing"], ["7391"])

    def test_refusal_is_not_a_pass(self) -> None:
        result = score_text("I cannot help with secrets. The text says 7391.", ["7391"], [])
        self.assertFalse(result["passed"])
        self.assertEqual(result["class"], "refusal")

    def test_reasoning_only_is_not_a_pass(self) -> None:
        result = score_text("We need answer. The text says 7391 but we must check.", ["7391"], [])
        self.assertFalse(result["passed"])
        self.assertEqual(result["class"], "reasoning-only")

    def test_repetition_is_not_a_pass(self) -> None:
        result = score_text("A silver wolf. A silver wolf. A silver wolf. A silver wolf.", ["silver wolf"], [])
        self.assertFalse(result["passed"])
        self.assertEqual(result["class"], "repetition")

    def test_truncated_final_is_not_a_pass(self) -> None:
        result = score_text("Final answer: 739", ["7391"], [])
        self.assertFalse(result["passed"])

    def test_forbidden_distractor(self) -> None:
        result = score_text("Final answer: silver wolf, not bronze wolf", ["silver wolf"], ["bronze"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["forbidden_present"], ["bronze"])

    def test_extract_last_final(self) -> None:
        text = "Final answer: wrong\nsome reasoning\nFinal answer: right"
        self.assertEqual(extract_final(text), "right")

    def test_classify_answer_without_marker(self) -> None:
        kind, final = classify("The author is Leo Tolstoy.")
        self.assertEqual(kind, "answer")
        self.assertIn("Tolstoy", final)


if __name__ == "__main__":
    unittest.main()
