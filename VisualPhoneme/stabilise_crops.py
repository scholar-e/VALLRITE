"""Remove frame-to-frame jitter from 96x96 mouth crops (a crop-pipeline fix; no model, no labels).

The third-party LRS3 test crops shake more than crops from this repository's pipeline, which smooths landmarks over
time. The frozen Auto-AVSR encoder is sensitive to that: on our own crops, per-frame Gaussian jitter of 2 px costs
4-9 points of greedy word WER and 4 px costs about 20; this stabiliser recovers nearly all of it. Each frame's global
translation relative to its predecessor is estimated by phase correlation, summed into a trajectory, and each frame is
shifted onto the moving average of that trajectory, so slow head motion stays and shake goes. The window (8 frames)
was chosen on LRS3 trainval and Seamless clips with synthetic jitter; no test clip or test label was used.

Writes the stabilised crops and a manifest that points at them.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def trajectory(frames: np.ndarray) -> np.ndarray:
    """Cumulative global translation [frames, 2] (x, y) of a uint8 [frames, height, width] clip."""
    f = frames.astype(np.float32)
    window = cv2.createHanningWindow(f.shape[1:][::-1], cv2.CV_32F)
    steps = [cv2.phaseCorrelate(f[i - 1], f[i], window)[0] for i in range(1, len(f))]
    return np.concatenate([np.zeros((1, 2)), np.cumsum(np.array(steps).reshape(-1, 2), 0)])


def smooth(path: np.ndarray, window: int) -> np.ndarray:
    padded = np.pad(path, ((window // 2, window - 1 - window // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, k], np.ones(window) / window, "valid") for k in range(2)], 1)


def shift(frames: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    out = np.empty_like(frames)
    for i, (dx, dy) in enumerate(offsets):
        out[i] = cv2.warpAffine(frames[i], np.float32([[1, 0, dx], [0, 1, dy]]), frames.shape[1:][::-1],
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def stabilise(frames: np.ndarray, window: int = 8) -> np.ndarray:
    path = trajectory(frames)
    return shift(frames, smooth(path, window) - path)


def self_check() -> None:
    rng = np.random.default_rng(0)
    still = np.repeat(cv2.GaussianBlur(rng.integers(0, 255, (96, 96), dtype=np.uint8), (0, 0), 3)[None], 40, 0)
    shaken = shift(still, rng.normal(0, 2, (40, 2)))
    residual = lambda clip: float(np.abs(trajectory(clip) - smooth(trajectory(clip), 8)).mean())
    assert residual(stabilise(shaken)) < 0.25 * residual(shaken), "stabilising must remove most injected jitter"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="rows with a 'video' .npy path under --data-root")
    parser.add_argument("--data-root", type=Path, default=Path("datasets/lrs3"))
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--output", required=True, help="directory name under --data-root for the stabilised crops")
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    cv2.setNumThreads(2)
    rows = [json.loads(line) for line in args.manifest.open()]
    for row in rows:
        target = Path(args.output) / Path(row["video"]).name
        (args.data_root / target).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.data_root / target, stabilise(np.load(args.data_root / row["video"]), args.window))
        row["video"] = str(target)
    args.output_manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
