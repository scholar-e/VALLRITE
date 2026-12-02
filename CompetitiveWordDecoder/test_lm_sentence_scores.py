import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from CompetitiveWordDecoder.lm_sentence_scores import completed_texts, server_log_probs


class ServerLogProbsTest(unittest.TestCase):
    def test_forces_sentence_tokens_and_sums_their_log_probs(self):
        sent = []

        def post(url, body):
            sent.append((url, body))
            if url.endswith("/tokenize"):
                return {"tokens": [7, 42]}
            return {"completion_probabilities": [{"logprob": -1.5}, {"logprob": -0.5}]}

        self.assertEqual(list(server_log_probs("http://x", ["a b"], post=post)), [(-2.0, 2)])
        completion = sent[1][1]
        self.assertEqual(completion["grammar"], "root ::= <[7]> <[42]>")
        self.assertEqual((completion["n_predict"], completion["post_sampling_probs"]), (2, False))


class CompletedTextsTest(unittest.TestCase):
    def test_resume_drops_truncated_line_and_rejects_other_scorer(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lm.jsonl.partial"
            path.write_text(json.dumps({"text": "a b", "lm_logprob": -1, "tokens": 2, "scorer": "m"})
                            + '\n{"text": "c')
            self.assertEqual(completed_texts(path, "m"), {"a b"})
            self.assertTrue(path.read_text().endswith("\n"))
            with self.assertRaises(SystemExit):
                completed_texts(path, "other")


if __name__ == "__main__":
    unittest.main()
