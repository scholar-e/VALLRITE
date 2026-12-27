"""Whole-face and mouth crops of LRS3 clips in one array, for our own face + lip phone model.

OUTPUT/<video path>.npy: uint8 [2, time, 96, 96]; 0 is the whole 224x224 frame scaled down (no landmarks needed), 1 the
Auto-AVSR mouth crop (autoavsr_crops). OUTPUT/index.jsonl: clip_id, video id, crops, frames, phonemes, transcript, split.
Split: "dev" is every clip of a random 5% of the talks, so that no dev talk is trained on (the old LRS3 validation set
shares 889 of its 913 talks with the training clips). Resumable: existing crops are kept.

--aligned-faces writes [1, time, 144, 144] instead: the aligned face from brows to chin at the scale of the mouth crop,
which is exactly its rows 46-141 and columns 24-119.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
from pathlib import Path
import random
import time

import cv2
import numpy as np

from VisualPhoneme.autoavsr_crops import (MEAN_FACE, crop_mouths, interpolate_landmarks, load_raw_landmarks,
                                          read_gray_frames)

LOGGER = logging.getLogger(__name__)
REFERENCE = np.load(MEAN_FACE)
FACE_MARGINS = (46, 2, 24, 24)


def process(job: tuple[dict, Path, Path, bool]) -> dict:
    row, root, output, aligned = job
    path = output / Path(row["video"]).relative_to("raw").with_suffix(".npy")
    record = {"clip_id": row["clip_id"], "talk": path.parent.name, "crops": str(path.relative_to(output)),
              "phonemes": row["phonemes"], "transcript": row["transcript"]}
    cv2.setNumThreads(1)
    try:
        if not path.exists():
            frames, landmarks = read_gray_frames(root / row["video"]), interpolate_landmarks(
                load_raw_landmarks(root / row["landmarks"]))
            if landmarks is None or abs(len(frames) - len(landmarks)) > 2:
                raise ValueError("no landmarks or a different number of them")
            count = min(len(frames), len(landmarks))
            if aligned:
                crops = crop_mouths(frames[:count], landmarks[:count], REFERENCE, FACE_MARGINS)[None]
            else:
                crops = np.stack([np.stack([cv2.resize(f, (96, 96), interpolation=cv2.INTER_AREA) for f in frames[:count]]),
                                  crop_mouths(frames[:count], landmarks[:count], REFERENCE)])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path.with_suffix(".tmp.npy"), crops, allow_pickle=False)
            path.with_suffix(".tmp.npy").rename(path)
        return record | {"frames": int(np.load(path, mmap_mode="r").shape[1])}
    except (OSError, ValueError, cv2.error) as error:
        return record | {"error": str(error)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", default=[
        Path(f"datasets/lrs3/manifests/{n}.jsonl") for n in ("train", "validation")])
    parser.add_argument("--data-root", type=Path, default=Path("datasets/lrs3"))
    parser.add_argument("--output", type=Path, default=Path("datasets/lrs3/face-lip-crops"))
    parser.add_argument("--aligned-faces", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True)
    rows = [row for path in args.manifests for row in map(json.loads, path.open())
            if row["video"].startswith("raw/trainval") and row["landmarks"]]
    talks = sorted({Path(r["video"]).parent.name for r in rows})
    dev = set(random.Random(0).sample(talks, len(talks) // 20))
    rows, started, done, failed, frames = rows[:args.limit], time.monotonic(), 0, 0, 0
    with ProcessPoolExecutor(args.workers) as pool, (args.output / "index.tmp").open("w") as index:
        for record in pool.map(process, ((r, args.data_root, args.output, args.aligned_faces) for r in rows), chunksize=16):
            done += 1
            if "error" in record:
                failed += 1
                LOGGER.warning("%s: %s", record["clip_id"], record["error"])
                continue
            frames += record["frames"]
            index.write(json.dumps(record | {"split": "dev" if record["talk"] in dev else "train"}) + "\n")
            if done % 1000 == 0:
                LOGGER.info("%d/%d clips, %d failed, %.0f frames/s", done, len(rows), failed,
                            frames / (time.monotonic() - started))
    (args.output / "index.tmp").rename(args.output / "index.jsonl")
    LOGGER.info("done: %d clips, %d failed, %.1f h, %d dev talks", done, failed, frames / 90000, len(dev))


if __name__ == "__main__":
    main()
