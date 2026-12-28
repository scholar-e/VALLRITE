import unittest

from VisualPhoneme.data import PHONE_TO_ID
from VisualPhoneme.train_face_lip import frame_phones


class FramePhonesTest(unittest.TestCase):
    def test_nearest_phone_or_silence(self):
        # frame centres are 0.02, 0.06, 0.10, ...; points at 0.05 and 0.13, then nothing within 0.1 s
        labels = frame_phones([[0.04, 0.06, "AY1"], [0.12, 0.14, "L"]], 8)
        ay, l = PHONE_TO_ID["AY"], PHONE_TO_ID["L"]
        self.assertEqual(labels.tolist(), [ay, ay, l, l, l, l, 0, 0])

    def test_no_usable_points_are_ignored(self):
        self.assertEqual(frame_phones([[0, 0.1, "SIL"]], 2).tolist(), [-100, -100])
