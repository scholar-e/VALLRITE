import random
import unittest

from CompetitiveWordDecoder.multipath_decoder import prompt, shown_paths, variants


class _Copy:
    def corrupt(self, phones, rng):
        return phones + [rng.choice("ABCDEFGH")], 1.0


class MultipathTest(unittest.TestCase):
    def test_shown_paths_interleave_sources_and_skip_duplicates(self):
        head, attention1, attention2 = [["A"], ["B"], ["C"]], [["A"], ["D"]], [["E"]]
        self.assertEqual(shown_paths([head, attention1, attention2]), [["A"], ["E"], ["B"], ["D"], ["C"]])

    def test_variants_are_distinct_and_start_with_the_centre(self):
        paths = variants(["X"], _Copy(), random.Random(0), 5)
        self.assertEqual(paths[0], ["X"])
        self.assertEqual(len({tuple(p) for p in paths}), 5)

    def test_prompt_numbers_paths(self):
        self.assertEqual(prompt([["AH", "B"], ["K"]]), "<S2S>\n<PHONEMES>\n1. AH B\n2. K\n</PHONEMES>\n<TEXT>\n")


if __name__ == "__main__":
    unittest.main()
