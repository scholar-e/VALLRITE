"""Auto-AVSR feature sequences for new text, stitched from real encoder-unseen clips (unit selection).

Bank: every clip of the given cached splits (Seamless; the encoder never saw them) is CTC force-aligned to its
transcript phones with a phone head, cutting its features into one segment per phone, keyed by (previous, phone,
next). Synthesis: each text's CMUdict phones are rendered by concatenating randomly drawn real segments, preferring
the same neighbours (encoder features carry context) and falling back to the phone alone. The output is an ordinary
cached split (features.npy + index.jsonl), so every phone source and the 9B pipeline run on it unchanged: transcripts
without video become rescorer fitting clips whose phone paths carry real visual noise.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from VisualPhoneme.data import PHONE_TO_ID
from VisualPhoneme.prepare_lrs3 import transcript_phones
from VisualPhoneme.train_autoavsr_phone_head import Split, build_head


def ctc_align(log_probs: np.ndarray, labels: list[int]) -> list[int]:
    """Viterbi CTC alignment -> first emission step of each label."""
    states = [0]
    for label in labels:
        states += [label, 0]
    states = np.array(states)
    steps, count = len(log_probs), len(states)
    skip = np.zeros(count, dtype=bool)
    skip[3::2] = states[3::2] != states[1:-2:2]  # label -> different next label may skip the blank between
    score = np.full(count, -np.inf)
    score[:2] = log_probs[0, states[:2]]
    back = np.zeros((steps, count), dtype=np.int8)
    for t in range(1, steps):
        stay, step = score, np.concatenate([[-np.inf], score[:-1]])
        jump = np.where(skip, np.concatenate([[-np.inf, -np.inf], score[:-2]]), -np.inf)
        moves = np.stack([stay, step, jump])
        back[t] = moves.argmax(0)
        score = moves.max(0) + log_probs[t, states]
    state = count - 1 if score[-1] >= score[-2] else count - 2
    first = [0] * len(labels)
    for t in range(steps - 1, -1, -1):
        if state % 2:
            first[state // 2] = t
        state -= int(back[t, state])
    return first


@torch.inference_mode()
def bank(head_path: Path, directories: list[Path]) -> tuple[list[np.ndarray], dict]:
    """-> memmapped features per split, {key: [(split, clip offset, start, stop)]}; keys (prev, phone, next),
    (phone,) and ("word", word); start/stop are frames within the clip."""
    checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
    arrays, units = [], {}
    for number, directory in enumerate(directories):
        split = Split(directory, torch.device("cpu"))
        head = build_head(checkpoint["config"], split.features.shape[1])
        head.load_state_dict(checkpoint["head"])
        head.eval()
        arrays.append(np.load(directory / "features.npy", mmap_mode="r"))
        for start in range(0, len(split.rows), 64):
            indices = list(range(start, min(start + 64, len(split.rows))))
            batch, lengths, _, _ = split.batch(indices, head.upsample)
            log_probs = head(batch, lengths // head.upsample).numpy()
            for slot, index in enumerate(indices):
                row = split.rows[index]
                labels = row["phone_ids"]
                if not labels or 2 * len(labels) + 1 > int(lengths[slot]):
                    continue
                peaks = [f // head.upsample for f in ctc_align(log_probs[slot, :int(lengths[slot])], labels)]
                # cut midway between spikes so each segment holds one phone's evidence; half a gap at the ends
                cuts = [(a + b + 1) // 2 for a, b in zip(peaks, peaks[1:])]
                first = max(0, peaks[0] - ((cuts[0] - peaks[0]) if cuts else 2))
                last = min(row["frames"], peaks[-1] + ((peaks[-1] - cuts[-1]) if cuts else 2) + 1)
                edges = [0, first] + cuts + [last, row["frames"]]
                names = ["<s>"] + labels + ["</s>"]
                for i in range(len(names)):  # lead-in, each phone, trailing silence
                    begin, end = edges[i], edges[i + 1]
                    if end <= begin:
                        continue
                    segment = (number, row["offset"], begin, end)
                    for key in keys(names, i):
                        units.setdefault(key, []).append(segment)
                counts = [len(transcript_phones(word)[0]) for word in row["transcript"].split()]
                if sum(counts) == len(labels):  # whole words: phone a..b spans edges[a + 1]..edges[b + 1]
                    for word, a, b in zip(row["transcript"].split(), np.cumsum([0] + counts), np.cumsum(counts)):
                        if b > a and edges[b + 1] > edges[a + 1]:
                            units.setdefault(("word", word), []).append(
                                (number, row["offset"], edges[a + 1], edges[b + 1]))
    return arrays, units


def keys(names: list, i: int) -> list[tuple]:
    """Bank keys of span i (lead-in, phone names[i], trailing silence), most specific first."""
    if i == 0 or i == len(names) - 1:
        return [(names[i],)]
    return [(names[i - 1], names[i], names[i + 1]), (names[i],)]


def render(words: list[tuple[str, list[int]]], read, units: dict, rng: random.Random,
           whole_words: bool = True) -> np.ndarray:
    """(word, phone ids) list -> frames (read(split, clip offset, start, stop) gives features or mouth crops):
    a real recording of each word when the bank has one, else its phones."""
    names = ["<s>"] + [phone for _, phones in words for phone in phones] + ["</s>"]
    spans, position = [[("<s>",)]], 1
    for word, phones in words:
        if whole_words and ("word", word) in units:
            spans.append([("word", word)])
        else:
            spans += [keys(names, position + j) for j in range(len(phones))]
        position += len(phones)
    spans.append([("</s>",)])
    parts = []
    for options in spans:
        parts.append(read(*rng.choice(next(units[k] for k in options if k in units))))
    return np.concatenate(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-pretrainall-20261207/best.pt"))
    parser.add_argument("--bank", type=Path, nargs="+", required=True, help="cached splits to cut segments from")
    parser.add_argument("--texts", type=Path, required=True, help="jsonl with clip_id and transcript")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--min-words", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--phones-only", action="store_true", help="never use whole-word recordings")
    parser.add_argument("--video", action="store_true",
                        help="splice the mouth crops instead (bank split DIR = prepared/X/features/NAME, crops listed in "
                             "prepared/X/manifest.jsonl); writes crops/ + manifest.jsonl for cache_autoavsr_features")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    arrays, units = bank(args.head, args.bank)
    if args.video:
        crops = []
        for directory in args.bank:
            root = directory.parent.parent
            videos = {json.loads(line)["clip_id"]: root / json.loads(line)["video"]
                      for line in (root / "manifest.jsonl").read_text().splitlines()}
            crops.append({json.loads(line)["offset"]: videos[json.loads(line)["clip_id"]]
                          for line in (directory / "index.jsonl").read_text().splitlines()})
        (args.output / "crops").mkdir(exist_ok=True)

        def read(number, offset, start, stop):
            return np.load(crops[number][offset], mmap_mode="r")[start:stop]
    else:
        def read(number, offset, start, stop):
            return arrays[number][offset + start:offset + stop]
    texts = [json.loads(line) for line in args.texts.read_text().splitlines()]
    rng = random.Random(args.seed)
    rng.shuffle(texts)
    rows, features, offset = [], [], 0
    for text in texts:
        phones, unknown, _ = transcript_phones(text["transcript"])
        if unknown or len(text["transcript"].split()) < args.min_words:
            continue
        ids = [PHONE_TO_ID[p] for p in phones]
        words = [(word, [PHONE_TO_ID[p] for p in transcript_phones(word)[0]]) for word in text["transcript"].split()]
        if sum(len(w) for _, w in words) != len(ids):
            continue
        frames = render(words, read, units, rng, not args.phones_only)
        if args.video:
            video = f"crops/{len(rows):06d}.npy"
            np.save(args.output / video, frames)
            rows.append({"clip_id": f"synth:{text['clip_id']}", "video": video, "frames": len(frames),
                         "transcript": text["transcript"], "phonemes": phones})
        else:
            features.append(frames)
            rows.append({"clip_id": f"synth:{text['clip_id']}", "offset": offset, "frames": len(frames),
                         "phone_ids": ids, "transcript": text["transcript"]})
        offset += len(frames)
        if len(rows) == args.count:
            break
    if args.video:
        (args.output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        np.save(args.output / "features.npy", np.concatenate(features).astype(np.float16))
        (args.output / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.output / "source.json").write_text(json.dumps({
        "bank": [str(p) for p in args.bank], "head": str(args.head), "texts": str(args.texts), "seed": args.seed,
        "clips": len(rows), "frames": offset, "units": len(units),
        "phones_only": args.phones_only, "video": args.video}, indent=2) + "\n")
    print(json.dumps({"clips": len(rows), "frames": offset, "units": len(units)}))


if __name__ == "__main__":
    main()
