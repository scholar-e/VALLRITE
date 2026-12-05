import math
import unittest

import torch

from CompetitiveWordDecoder.posterior_fused_decoding import (
    extend_many, initial_ctc_state, sequence_log_probability)
from CompetitiveWordDecoder.posterior_rescoring import ctc_log_likelihood, select


class PosteriorRescoringTest(unittest.TestCase):
    def test_ctc_likelihood_matches_enumerated_alignments(self):
        torch.manual_seed(0)
        log_probabilities = torch.randn(4, 3).log_softmax(-1)
        total = []
        for path in torch.cartesian_prod(*[torch.arange(3)] * 4).tolist():
            collapsed, previous = [], None
            for label in path:
                if label != previous and label != 0:
                    collapsed.append(label)
                previous = label
            if collapsed == [1, 2]:
                total.append(sum(float(log_probabilities[t, label]) for t, label in enumerate(path)))
        expected = max(total) + math.log(sum(math.exp(v - max(total)) for v in total))
        self.assertAlmostEqual(ctc_log_likelihood(log_probabilities, [1, 2]), expected, places=6)
        self.assertEqual(ctc_log_likelihood(log_probabilities[:1], [1, 2]), -math.inf)

    def test_select_uses_weights_and_breaks_ties_by_rank(self):
        groups = [{"ctc": -5.0, "ranker": -1.0, "words_count": 3, "unknown": 0, "first_index": 0},
                  {"ctc": -2.0, "ranker": -3.0, "words_count": 3, "unknown": 0, "first_index": 1}]
        self.assertIs(select(groups, {"ctc": 1, "ranker": 0, "words": 0, "unknown": 0}), groups[1])
        self.assertIs(select(groups, {"ctc": 0, "ranker": 1, "words": 0, "unknown": 0}), groups[0])
        self.assertIs(select(groups, {"ctc": 1, "ranker": 1.5, "words": 0, "unknown": 0}), groups[0])
        self.assertIs(select(groups, {"ctc": 0, "ranker": 0, "words": 1, "unknown": 0}), groups[0])

    def test_zero_ctc_weight_ignores_infeasible_ctc(self):
        # 0 * -inf is nan; a zero weight must leave an infeasible (ctc=-inf) sentence selectable.
        groups = [{"ctc": -math.inf, "ranker": -1.0, "words_count": 3, "unknown": 0, "first_index": 0},
                  {"ctc": -2.0, "ranker": -3.0, "words_count": 3, "unknown": 0, "first_index": 1}]
        self.assertIs(select(groups, {"ctc": 0, "ranker": 1, "words": 0, "unknown": 0}), groups[0])
        self.assertIs(select(groups, {"ctc": 1, "ranker": 1, "words": 0, "unknown": 0}), groups[1])

    def test_zero_weights_never_give_nan_scores(self):
        from CompetitiveWordDecoder.posterior_decoder_rescoring import errors, score
        from CompetitiveWordDecoder.posterior_fused_decoding import Hypothesis
        infeasible = {"decoder": -1.0, "ctc": -math.inf, "words": 2, "unknown": 0, "errors": 0}
        feasible = {"decoder": -5.0, "ctc": -3.0, "words": 2, "unknown": 0, "errors": 2}
        self.assertEqual(score(infeasible, (0.0, 0.0, 0.0)), -1.0)
        # Before the fix the nan-scored first candidate won max() no matter its order.
        self.assertEqual(errors([{"candidates": [feasible, infeasible]}], (0.0, 0.0, 0.0)), 0)
        self.assertEqual(errors([{"candidates": [infeasible, feasible]}], (1.0, 0.0, 0.0)), 2)
        hypothesis = Hypothesis([], "", -1.0, ["a"], 0, -math.inf, None, -1)
        self.assertEqual(hypothesis.score({"ctc": 0.0, "words": 0.0, "unknown": -5.0}), -1.0)

    def test_incremental_extension_matches_whole_sequence_likelihood(self):
        torch.manual_seed(1)
        log_probabilities = torch.randn(12, 5).log_softmax(-1).double()
        words = [[1, 2], [2, 2, 3], [], [4]]
        start = initial_ctc_state(log_probabilities)[None].expand(2, -1, -1)
        states, last = start, torch.tensor([-1, -1])
        prefix = torch.zeros(2, dtype=torch.double)
        sequences = [[], []]
        for word in words:  # second hypothesis receives words in a different grouping
            states, last, prefix = extend_many(log_probabilities, states, last, prefix,
                                               [word, word[:1]])
            sequences[0] += word
            sequences[1] += word[:1]
        for row, sequence in enumerate(sequences):
            self.assertAlmostEqual(float(sequence_log_probability(states)[row:row + 1][0]),
                                   ctc_log_likelihood(log_probabilities.float(), sequence), places=4)
        self.assertGreaterEqual(float(prefix[0]), float(sequence_log_probability(states)[0]))


if __name__ == "__main__":
    unittest.main()


class LanguageModelFeatureTest(unittest.TestCase):
    def test_lm_weight_can_change_the_choice(self):
        from CompetitiveWordDecoder.posterior_rescoring import select
        groups = [{"ctc": -1.0, "ranker": 0.0, "words_count": 3, "unknown": 0, "lm": -30.0, "first_index": 0},
                  {"ctc": -2.0, "ranker": 0.0, "words_count": 3, "unknown": 0, "lm": -10.0, "first_index": 1}]
        base = {"ctc": 1, "ranker": 0, "words": 0, "unknown": 0}
        self.assertIs(select(groups, base), groups[0])
        self.assertIs(select(groups, {**base, "lm": 0.1}), groups[1])


class PooledFitTest(unittest.TestCase):
    def test_vectorised_fit_matches_grid_search(self):
        import random
        from CompetitiveWordDecoder import posterior_rescoring as rescoring
        from CompetitiveWordDecoder.pooled_rescoring import fit
        rng = random.Random(0)
        clips = [{"groups": [{"ctc": rng.uniform(-30, 0), "ranker": rng.uniform(-5, 0), "words_count": rng.randint(1, 9),
                              "unknown": rng.randint(0, 1), "lm": rng.uniform(-60, -5), "errors": rng.randint(0, 6), "first_index": i}
                             for i in range(rng.randint(1, 6))]} for _ in range(40)]
        saved = dict(rescoring.GRID)
        rescoring.GRID.update(words=(-1.0, 0.0, 1.0), lm=(0.0, 0.5, 1.0))
        try:
            expected = rescoring.fit(clips, rescoring.FEATURES + ("lm",))
            self.assertEqual(fit(clips, rescoring.FEATURES + ("lm",))[1], expected[1])
        finally:
            rescoring.GRID.clear(); rescoring.GRID.update(saved)


class MbrTest(unittest.TestCase):
    def test_consensus_beats_a_lone_top_score(self):
        import numpy as np
        from CompetitiveWordDecoder.mbr_rescoring import mbr_index
        # candidate 0 scores best alone; 1 and 2 agree with each other (distance 0) and together outweigh it
        scores = np.array([0.0, -0.3, -0.3])
        distances = np.array([[0, 3, 3], [3, 0, 0], [3, 0, 0]], dtype=float)
        self.assertEqual(mbr_index(scores, distances, 0.0), 0)
        self.assertEqual(mbr_index(scores, distances, 1.0), 1)
        self.assertEqual(mbr_index(np.array([0.0, -np.inf]), np.array([[0, 2], [2, 0]], dtype=float), 1.0), 0)
