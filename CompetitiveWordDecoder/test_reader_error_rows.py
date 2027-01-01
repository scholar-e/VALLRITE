import unittest

from CompetitiveWordDecoder.reader_error_rows import groups, halves


class Halves(unittest.TestCase):
    def test_people_and_sessions_stay_together(self):
        clip = lambda s, p, n: f"seamless:x/train/V00_S{s}_I1_P{p}/{n:04d}"
        # person 2 joins sessions 1 and 2; session 3 stands alone
        ids = [clip(1, 1, 0), clip(1, 2, 0), clip(2, 2, 0), clip(2, 3, 0), clip(3, 4, 0), clip(3, 4, 1)]
        self.assertEqual([len(g) for g in groups(ids)], [4, 2])
        a, b = halves(ids)
        self.assertEqual(sorted(a + b), sorted(ids))
        who = lambda part: {x for c in part for x in (c.split("_")[1], c.split("/")[-2].split("_")[3])}
        self.assertFalse(who(a) & who(b))


if __name__ == "__main__":
    unittest.main()
