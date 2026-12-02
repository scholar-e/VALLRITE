"""Regression tests for the VisualPhoneme audit fixes (CPU only; never signals a real trainer)."""
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from VisualPhoneme.atomic_io import atomic_save, atomic_write_text


def padded_pair(model, make_input, short=7, long=19):
    """Logits of a short clip alone vs. padded next to a longer clip (eval mode)."""
    model.eval()
    with torch.no_grad():
        alone = model(*make_input([short]), torch.tensor([short]))
        batched = model(*make_input([short, long]), torch.tensor([short, long]))
    return alone[:short, 0], batched[:short, 0]


class PaddingInvarianceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.clip = torch.rand(19, 1, 32, 32)
        self.points = torch.randn(19, 41, 2)

    def videos(self, lengths):
        batch = torch.zeros(len(lengths), max(lengths), 1, 32, 32)
        for slot, length in enumerate(lengths):
            batch[slot, :length] = self.clip[:length] if slot == 0 else torch.rand(length, 1, 32, 32)
        return (batch,)

    def landmarks(self, lengths):
        points = torch.zeros(len(lengths), max(lengths), 41, 2)
        mask = torch.zeros(len(lengths), max(lengths), dtype=torch.bool)
        for slot, length in enumerate(lengths):
            points[slot, :length] = self.points[:length] if slot == 0 else torch.randn(length, 41, 2)
            mask[slot, :length] = True
        return points, mask

    def test_image_models(self):
        from VisualPhoneme.model import CompactVisualPhoneme, LargeVisualPhoneme
        for model in (CompactVisualPhoneme(), LargeVisualPhoneme(width=32)):
            with self.subTest(model=type(model).__name__):
                torch.testing.assert_close(*padded_pair(model, self.videos))

    def test_landmark_and_fusion_models(self):
        from VisualPhoneme.model import CompactGatedFusionVisualPhoneme, CompactLandmarkPhoneme
        torch.testing.assert_close(*padded_pair(CompactLandmarkPhoneme(), self.landmarks))
        fusion = lambda lengths: (*self.videos(lengths), *self.landmarks(lengths))
        torch.testing.assert_close(*padded_pair(CompactGatedFusionVisualPhoneme(), fusion))

    def test_context_phone_head(self):
        from VisualPhoneme.train_phone_head import ContextPhoneHead
        head = ContextPhoneHead(torch.nn.Linear(16, 40)).eval()
        torch.nn.init.normal_(head.output.weight)
        features = torch.randn(2, 19, 16)
        with torch.no_grad():
            alone = head(features[:1, :7], torch.tensor([7]))
            batched = head(features, torch.tensor([7, 19]))
        torch.testing.assert_close(alone[0], batched[0, :7])

    def test_old_checkpoints_still_load(self):
        from VisualPhoneme.model import CompactVisualPhoneme
        state = CompactVisualPhoneme().state_dict()
        self.assertTrue(any(key.startswith("temporal.0.layers.") for key in state))
        CompactVisualPhoneme().load_state_dict(state, strict=True)


class ResumeOrderTest(unittest.TestCase):
    def test_epoch_sampler_resumes_after_finished_batches(self):
        from VisualPhoneme.train import EpochSampler
        sampler = EpochSampler(10, seed=3)
        sampler.set_epoch(2)
        full = list(sampler)
        sampler.set_epoch(2, skip=4)
        self.assertEqual(list(sampler), full[4:])
        self.assertEqual(len(sampler), 6)
        sampler.set_epoch(3)
        self.assertNotEqual(list(sampler), full)

    def test_phone_head_batches_cross_epochs_without_skipping(self):
        from VisualPhoneme.train_phone_head import batch_indices
        stream = [index for step in range(5) for index in batch_indices(step, 4, 10)]
        self.assertEqual(sorted(stream[:10]), list(range(10)))
        self.assertEqual(sorted(stream[10:20]), list(range(10)))
        # unchanged when no batch crosses a boundary (resume compatibility)
        order = torch.randperm(8, generator=torch.Generator().manual_seed(42)).tolist()
        self.assertEqual(batch_indices(1, 4, 8), order[4:8])


class ExportTest(unittest.TestCase):
    def test_fold_heads_must_match_their_position(self):
        from VisualPhoneme.data import PHONEMES
        from VisualPhoneme.export_phone_posteriors import load_heads
        from VisualPhoneme.train_autoavsr_phone_head import build_head
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for fold in range(2):
                config = {"upsample": 2, "dropout": 0.0, "folds": 2, "held_out_fold": fold}
                path = Path(directory) / f"fold{fold}.pt"
                torch.save({"head": build_head(config, 8).state_dict(), "config": config,
                            "phones": PHONEMES}, path)
                paths.append(path)
            self.assertEqual(len(load_heads(paths, 8, torch.device("cpu"))), 2)
            with self.assertRaises(ValueError):
                load_heads(paths[::-1], 8, torch.device("cpu"))
            with self.assertRaises(ValueError):
                load_heads(paths + paths[:1], 8, torch.device("cpu"))
            load_heads(paths[1:], 8, torch.device("cpu"))  # a single head is not cross-fitted

    def test_piece_pairs_recover_learned_merges(self):
        from VisualPhoneme.data import PHONE_TO_ID
        from VisualPhoneme.prepare_lrs3 import transcript_phones
        from VisualPhoneme.train_autoavsr_phone_head import (apply_unit_targets, learn_phone_pieces,
                                                             piece_pairs)
        texts = ["the cat sat on the mat", "the hat", "about the cat"]
        rows = [{"transcript": t, "phone_ids": [PHONE_TO_ID[p] for p in transcript_phones(t)[0]]}
                for t in texts]
        units, pairs = learn_phone_pieces(rows, 4)
        self.assertEqual(piece_pairs(units), pairs)
        self.assertEqual(apply_unit_targets(rows, units), 0)


class AtomicWriteTest(unittest.TestCase):
    def test_atomic_writes_leave_no_temporary(self):
        with tempfile.TemporaryDirectory() as directory:
            atomic_write_text(Path(directory) / "a.json", "{}\n")
            atomic_save({"x": torch.ones(2)}, Path(directory) / "b.pt")
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["a.json", "b.pt"])
            self.assertEqual(torch.load(Path(directory) / "b.pt")["x"].sum().item(), 2)


class ThermalUnavailableTest(unittest.TestCase):
    def run_monitor(self, temperatures, limit, polls=3):
        from VisualPhoneme.thermal import monitor
        with tempfile.TemporaryDirectory() as directory, \
                patch("VisualPhoneme.thermal.ProcessTree") as tree_class, \
                patch("VisualPhoneme.thermal.temperatures", return_value=temperatures), \
                patch("VisualPhoneme.thermal.signal.signal"), \
                patch("VisualPhoneme.thermal.time.sleep"):
            tree = tree_class.return_value
            tree.alive.side_effect = [True] * polls + [False] * 5
            monitor(12345, Path(directory), True, unavailable_limit=limit)
            return tree, (Path(directory) / "PAUSE").exists()

    def test_short_outage_pauses_without_pause_file(self):
        tree, paused = self.run_monitor((None, None), limit=3600)
        self.assertEqual(tree.stop.call_count, 3)
        self.assertFalse(paused)

    def test_long_outage_resumes_and_requests_pause(self):
        tree, paused = self.run_monitor((None, None), limit=0)
        tree.stop.assert_not_called()
        self.assertTrue(paused)
        self.assertIn(signal.SIGCONT, [call.args[0] for call in tree.signal_stopped.call_args_list])

    def test_long_outage_still_obeys_a_hot_gpu(self):
        tree, paused = self.run_monitor((85, None), limit=0)
        self.assertEqual(tree.stop.call_count, 3)
        self.assertTrue(paused)

    def test_cli_unchanged_and_exits_cleanly(self):
        """The trainer starts ``thermal.py`` by path with these exact arguments."""
        script = Path(__file__).resolve().parents[1] / "thermal.py"
        target = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with tempfile.TemporaryDirectory() as directory:
                watchdog = subprocess.Popen([sys.executable, str(script), "--parent", str(target.pid),
                                             "--output-dir", directory],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(1.5)
                self.assertIsNone(watchdog.poll())
                watchdog.terminate()
                self.assertEqual(watchdog.wait(timeout=10), 0)
                self.assertTrue((Path(directory) / "train.log").exists())
                target.send_signal(signal.SIGCONT)  # in case real sensors were unavailable
                self.assertIsNone(target.poll())
        finally:
            target.kill()
            target.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
