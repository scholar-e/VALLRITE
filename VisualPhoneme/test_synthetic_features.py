import numpy as np

from VisualPhoneme.synthetic_features import ctc_align, keys


def test_ctc_align_finds_first_emission():
    # blank, A, A, blank, B, B, blank, B (repeat needs the blank), blank
    path = [0, 1, 1, 0, 2, 2, 0, 2, 0]
    log_probs = np.full((len(path), 3), np.log(0.05))
    log_probs[np.arange(len(path)), path] = np.log(0.9)
    assert ctc_align(log_probs, [1, 2, 2]) == [1, 4, 7]


def test_keys_prefer_context():
    names = ["<s>", 5, 6, "</s>"]
    assert keys(names, 0) == [("<s>",)] and keys(names, 3) == [("</s>",)]
    assert keys(names, 2) == [(5, 6, "</s>"), (6,)]
