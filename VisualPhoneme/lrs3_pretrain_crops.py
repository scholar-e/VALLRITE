"""Auto-AVSR mouth crops for LRS3 clips without supplied landmarks (pretrain), via FAN landmarks.

``segments``: cut pretrain recordings into trainval-like utterances from their word timings: split at pauses over
``--max-gap`` s or spans over ``--max-seconds``; keep 3+ words, every word in CMUdict (a dropped word would leave
unlabelled lip motion). A seeded random sample of ``--clips`` segments is written as a manifest.

``crop``: for each manifest row (whole clip, or ``frame_start``:``frame_end`` of it), FAN landmarks
(``fan_landmarks``) then ``autoavsr_crops.crop_mouths``. Writes uint8 [time, 96, 96] crops under ``--crops`` and an
``npy-mouth`` manifest for ``cache_autoavsr_features``. Resumable: existing crops are kept.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import random
import time

import cv2
import numpy as np

from VisualPhoneme.autoavsr_crops import MEAN_FACE, WINDOW_MARGIN, crop_mouths
from VisualPhoneme.prepare_lrs3 import cmudict_pronunciation, normalize_word, read_timed_words, strip_stress
from VisualPhoneme.data import PHONE_TO_ID

LOGGER = logging.getLogger(__name__)


def segment(words: list[tuple[str, float, float]], max_gap: float, max_seconds: float) -> list[list]:
    groups, current = [], []
    for word in words:
        if current and (word[1] - current[-1][2] > max_gap or word[2] - current[0][1] > max_seconds):
            groups.append(current)
            current = []
        current.append(word)
    return groups + ([current] if current else [])


def pronounce(word: str) -> list[str]:
    return [p for p in (strip_stress(p) for p in cmudict_pronunciation(normalize_word(word))) if p in PHONE_TO_ID]


def segments(args) -> None:
    test_ids = {json.loads(line)["clip_id"] for line in Path("datasets/lrs3/manifests/test.jsonl").open()}
    rows = []
    for text in sorted((args.data_root / "raw" / "pretrain").glob("*/*.txt")):
        video = text.with_suffix(".mp4")
        for group in segment(read_timed_words(text), args.max_gap, args.max_seconds):
            phones = [pronounce(w) for w, _, _ in group]
            if len(group) < 3 or not all(phones):
                continue
            start = max(0, int(np.floor((group[0][1] - 0.04) * 25)))
            end = int(np.ceil((group[-1][2] + 0.04) * 25))
            if end - start < WINDOW_MARGIN:
                continue
            relative = video.relative_to(args.data_root)
            rows.append({"clip_id": f"lrs3:{relative.with_suffix('').as_posix()}@{start}:{end}",
                         "dataset": "LRS3", "split": "pretrain", "source_type": "video", "video": str(relative),
                         "frame_start": start, "frame_end": end, "frames": end - start, "fps": 25,
                         "transcript": " ".join(normalize_word(w) for w, _, _ in group),
                         "phonemes": [p for ps in phones for p in ps]})
    assert not test_ids & {r["clip_id"] for r in rows}
    LOGGER.info("%d eligible segments, %.1f h", len(rows), sum(r["frames"] for r in rows) / 25 / 3600)
    random.Random(args.seed).shuffle(rows)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows[:args.clips]))


def read_rgb(path: Path, start: int, end: int | None) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    while end is None or len(frames) < end - start:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def crop(args) -> None:
    from VisualPhoneme.fan_landmarks import clip_landmarks, load_model
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    model, reference = load_model(), np.load(MEAN_FACE, allow_pickle=False)
    out_rows, failed, frames_done, started = [], 0, 0, time.monotonic()

    def destination(row):
        stem = Path(row["video"]).with_suffix("")
        suffix = f"_{row['frame_start']}_{row['frame_end']}" if "frame_start" in row else ""
        return args.crops / f"{stem}{suffix}.npy"

    todo = [r for r in rows if not destination(r).exists()]
    done = {id(r) for r in rows} - {id(r) for r in todo}
    LOGGER.info("%d rows, %d already cropped", len(rows), len(done))
    read = lambda r: read_rgb(args.data_root / r["video"], r.get("frame_start", 0), r.get("frame_end"))
    with ThreadPoolExecutor(4) as pool:  # decode ahead of the GPU
        # Bounded prefetch: pool.map would submit every clip at once and hold all decoded frames in RAM (OOM).
        ahead = [pool.submit(read, r) for r in todo[:16]]
        for number, row in enumerate(todo, 1):
            frames = ahead.pop(0).result()
            if number + 15 < len(todo):
                ahead.append(pool.submit(read, todo[number + 15]))
            try:
                landmarks = clip_landmarks(model, frames) if len(frames) >= WINDOW_MARGIN else None
                if landmarks is None:
                    raise ValueError("no face or too short")
                patches = crop_mouths([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames], landmarks, reference)
                path = destination(row)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path.with_suffix(".tmp.npy"), patches, allow_pickle=False)
                path.with_suffix(".tmp.npy").rename(path)
                frames_done += len(patches)
            except (ValueError, cv2.error) as error:
                failed += 1
                LOGGER.warning("%s: %s", row["clip_id"], error)
            if number % 200 == 0:
                LOGGER.info("%d/%d cropped, %d failed, %.0f frames/s", number, len(todo), failed,
                            frames_done / (time.monotonic() - started))
    for row in rows:
        path = destination(row)
        if path.exists():
            out_rows.append({**{k: v for k, v in row.items() if k not in ("frame_start", "frame_end")},
                             "source_type": "npy-mouth", "video": str(path.relative_to(args.data_root)),
                             "frames": int(np.load(path, mmap_mode="r").shape[0])})
    args.output.write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    LOGGER.info("wrote %d npy-mouth rows (%d failed)", len(out_rows), len(rows) - len(out_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("segments", "crop"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets/lrs3"))
    parser.add_argument("--manifest", type=Path, help="crop: input manifest")
    parser.add_argument("--crops", type=Path, default=Path("datasets/lrs3/fan-crops"))
    parser.add_argument("--clips", type=int, default=30000)
    parser.add_argument("--max-gap", type=float, default=0.5)
    parser.add_argument("--max-seconds", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--output", type=Path, required=True, help="output manifest")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s",
                        handlers=[logging.FileHandler(args.output.with_suffix(".log")), logging.StreamHandler()],
                        force=True)
    {"segments": segments, "crop": crop}[args.mode](args)


if __name__ == "__main__":
    main()
