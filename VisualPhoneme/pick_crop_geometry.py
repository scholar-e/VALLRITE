"""Per-clip crop geometry pick (a crop-pipeline fix; no labels): stabilise a 96x96 mouth crop, then of 25 zoom/shift
variants keep the one the frozen Auto-AVSR word CTC is most confident on (mean over frames of its best class's log
posterior).

Measured on non-test clips (greedy word-CTC WER): own LRS3 crops 16.13 -> 15.48%, Seamless crops 43.64 -> 42.48%.
Averaging the encoder output over the variants instead of picking one is worse everywhere.

Writes the picked crops under --data-root/--output (same relative paths) and a manifest that points at them; each
row gains "geometry": [zoom, dx, dy].
"""
import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from VisualPhoneme.autoavsr_encoder import autoavsr_video_transform, load_autoavsr_ctc
from VisualPhoneme.stabilise_crops import stabilise
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)
ZOOMS = (0.86, 0.93, 1.0, 1.08, 1.16)
GRID = [(z, dx, dy) for z in ZOOMS for dx, dy in ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4))]


def warp(frames: np.ndarray, zoom: float, dx: float, dy: float) -> np.ndarray:
    """Zoom about the crop centre, then shift, a uint8 [frames, 96, 96] clip."""
    m = np.float32([[zoom, 0, (1 - zoom) * 48 + dx], [0, zoom, (1 - zoom) * 48 + dy]])
    return np.stack([cv2.warpAffine(f, m, (96, 96), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                     for f in frames])


@torch.inference_mode()
def confidence(model, clips: list[np.ndarray]) -> np.ndarray:
    """[clips, variants]: mean over frames of the best word-CTC class's log posterior."""
    result = np.zeros((len(clips), len(GRID)))
    for v, params in enumerate(GRID):
        for start in range(0, len(clips), 24):
            videos = [autoavsr_video_transform(torch.from_numpy(warp(c, *params))) for c in clips[start:start + 24]]
            lengths = torch.tensor([len(x) for x in videos])
            batch = videos[0].new_zeros(len(videos), int(lengths.max()), *videos[0].shape[1:])
            for k, x in enumerate(videos):
                batch[k, :len(x)] = x
            with torch.autocast("cuda", dtype=torch.float16):
                logp = model.ctc_lo(model.encoder(batch.cuda(), lengths.cuda())).float().log_softmax(-1)
            for k in range(len(videos)):
                result[start + k, v] = float(logp[k, :int(lengths[k])].max(-1).values.mean())
    return result


def self_check() -> None:
    dot = np.zeros((2, 96, 96), np.uint8)
    dot[:, 40, 50] = 255
    assert np.array_equal(warp(dot, 1.0, 0, 0), dot), "the identity variant must return the crop unchanged"
    assert warp(dot, 1.0, 4, 0)[0, 40, 54] == 255 and warp(dot, 1.0, 0, -4)[0, 36, 50] == 255, "shifts are x, y pixels"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/pretrained/autoavsr/LRS3_V_WER19.1/model.pth"))
    parser.add_argument("--manifest", type=Path, required=True, help="rows with a 'video' .npy path under --data-root")
    parser.add_argument("--data-root", type=Path, default=Path("datasets/lrs3"))
    parser.add_argument("--window", type=int, default=8, help="stabiliser window; 0: the crops are stabilised already")
    parser.add_argument("--zooms", type=float, nargs="+", default=list(ZOOMS), help="zoom factors of the variants (below 1 shrinks the mouth; each with five shifts)")
    parser.add_argument("--output", required=True, help="directory name under --data-root for the picked crops")
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    GRID[:] = [(z, dx, dy) for z in args.zooms for _, dx, dy in GRID[:5]]
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True)
    rows = [json.loads(line) for line in args.manifest.open()]
    model = load_autoavsr_ctc(args.checkpoint).cuda().eval()
    order = sorted(range(len(rows)), key=lambda i: rows[i]["frames"])  # similar lengths share a batch
    counts = np.zeros(len(GRID), dtype=int)
    (args.data_root / args.output).mkdir(parents=True, exist_ok=True)
    with ThermalGuard(args.data_root / args.output, True):
        for start in range(0, len(order), 240):  # 240 clips in memory at a time
            part = order[start:start + 240]
            clips = [np.load(args.data_root / rows[i]["video"], allow_pickle=False) for i in part]
            if args.window:
                clips = [stabilise(c, args.window) for c in clips]
            for i, clip, pick in zip(part, clips, confidence(model, clips).argmax(1)):
                target = Path(args.output) / rows[i]["video"]
                (args.data_root / target).parent.mkdir(parents=True, exist_ok=True)
                np.save(args.data_root / target, warp(clip, *GRID[pick]))
                rows[i] = dict(rows[i], video=str(target), geometry=list(GRID[pick]))
                counts[pick] += 1
            LOGGER.info("%d/%d clips", min(start + 240, len(rows)), len(rows))
    args.output_manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    LOGGER.info("picks per variant: %s", dict(zip(map(str, GRID), counts.tolist())))


if __name__ == "__main__":
    main()
