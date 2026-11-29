import unittest

import torch

from CompetitiveWordDecoder.learned_reranker import NAMES, choose, consensus, train


def clip(good: int, n: int = 4) -> dict:
    """Candidate ``good`` has no errors and the highest 'ctc' feature; the others have 3 errors each."""
    x = torch.randn(n, len(NAMES)) * 0.1
    x[good, 0] += 2.0
    groups = [{"words": ["w"], "first_index": i, "errors": 0 if i == good else 3} for i in range(n)]
    return {"x": x, "groups": groups, "errors": torch.tensor([float(g["errors"]) for g in groups]),
            "reference": ["a", "b", "c"]}


class LearnedRerankerTest(unittest.TestCase):
    def test_learns_to_pick_the_low_error_candidate(self):
        torch.manual_seed(0)
        clips = [clip(i % 4) for i in range(40)]
        for model in ("linear", "mlp"):
            net = train(clips, model, 1e-4, steps=200)
            self.assertEqual(sum(choose(net, c)["errors"] for c in clips), 0, model)

    def test_consensus_is_low_for_the_majority_sentence(self):
        groups = [{"words": ["a", "b"], "ranker": 0.0}, {"words": ["a", "b"], "ranker": 0.0},
                  {"words": ["x", "y"], "ranker": 0.0}]
        values = consensus(groups, "ranker")
        self.assertLess(values[0], values[2])
        self.assertAlmostEqual(values[0], 1 / 3)


if __name__ == "__main__":
    unittest.main()
