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


def test_pretrained_encoder_starts_without_the_face_and_learns_slower_below(tmp_path):
    import torch
    from VisualPhoneme.raven_encoder import RavenEncoder
    from VisualPhoneme.train_face_lip import FaceLipPhones, PretrainedPhones
    torch.save(RavenEncoder(16, 2, 32, 2, True).state_dict(), tmp_path / "encoder.pth")
    torch.save({"model": FaceLipPhones(24, 1, 2).state_dict()}, tmp_path / "face.pt")
    model = PretrainedPhones(tmp_path / "encoder.pth", "both", tmp_path / "face.pt").eval()
    video, lengths = torch.randn(2, 1, 6, 1, 132, 132), torch.tensor([6, 4])
    other = video.clone()
    other[..., :44, :] = 0  # above the mouth crop
    with torch.no_grad():
        assert torch.equal(model(video, lengths, None), model(other, lengths, None))
        model.join.weight.normal_()
        assert not torch.equal(model(video, lengths, None), model(other, lengths, None))
    rates = [model.rate(n, 0.5) for n in ("encoder.frontend.x", "encoder.encoders.0.x", "encoder.encoders.1.x", "encoder.after_norm.weight", "join.weight")]
    assert rates == [0.125, 0.25, 0.5, 1.0, 1.0]
    assert not any(m.training for m in model.train().modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
