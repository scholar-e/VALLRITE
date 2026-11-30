import itertools
import unittest

import numpy as np
import torch

from VisualPhoneme.train_autoavsr_phone_head import CLASSES, PhoneHead
from VisualPhoneme.train_phone_attention import EOS, PhoneAttention, ctc_extend, joint_beam, teacher_batch


def collapse(path):
    out, previous = [], None
    for p in path:
        if p != previous and p != 0:
            out.append(p)
        previous = p
    return out


class CtcPrefixTest(unittest.TestCase):
    def test_prefix_and_final_scores_match_brute_force(self):
        rng = np.random.default_rng(0)
        steps, classes = 4, 3
        x = np.log(rng.dirichlet(np.ones(classes), steps))
        paths = [(np.exp(sum(x[t, p] for t, p in enumerate(path))), collapse(path))
                 for path in itertools.product(range(classes), repeat=steps)]
        prefix = lambda g: sum(p for p, out in paths if out[:len(g)] == g)
        exact = lambda g: sum(p for p, out in paths if out == g)
        # empty prefix, then extend [1] by every phone
        r_n, r_b = np.full((steps, 1), -np.inf), np.cumsum(x[:, 0])[:, None]
        psi, new_n, new_b = ctc_extend(x, r_n, r_b, np.array([-1]), np.array([[1, 2]]))
        np.testing.assert_allclose(np.exp(psi[0]), [prefix([1]), prefix([2])])
        psi2, n2, b2 = ctc_extend(x, new_n[:, :, 0], new_b[:, :, 0], np.array([1]), np.array([[1, 2]]))
        np.testing.assert_allclose(np.exp(psi2[0]), [prefix([1, 1]), prefix([1, 2])])
        np.testing.assert_allclose(np.exp(np.logaddexp(n2[-1, 0, 1], b2[-1, 0, 1])), exact([1, 2]))


class PhoneAttentionTest(unittest.TestCase):
    def test_teacher_batch_and_beam_shapes(self):
        inputs, targets = teacher_batch([[3, 4], [5]], "cpu")
        self.assertEqual(inputs.tolist(), [[EOS, 3, 4], [EOS, 5, 0]])
        self.assertEqual(targets.tolist(), [[3, 4, EOS], [5, EOS, -100]])
        torch.manual_seed(0)
        model = PhoneAttention(PhoneHead(width=16, upsample=2, dropout=0.0, layers=1, hidden=16), 1, 0.0).eval()
        with torch.no_grad():
            ctc, memory, padding = model.encode(torch.randn(1, 6, 16), torch.tensor([6]))
        self.assertEqual(tuple(ctc.shape), (1, 12, CLASSES))
        found = joint_beam(model, ctc[0].double().numpy(), memory, padding, beam=4, top_n=3, pre_beam=3)
        self.assertEqual(len(found), 3)
        self.assertEqual(len({tuple(f[0]) for f in found}), 3)
        self.assertTrue(all(found[i][1] >= found[i + 1][1] for i in range(2)))


if __name__ == "__main__":
    unittest.main()
