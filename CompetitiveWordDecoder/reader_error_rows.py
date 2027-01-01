"""9B training rows with our own reader's real mistakes on conversation (Seamless) clips.

The reader has trained on these clips, so its own paths there are too clean. ``folds`` splits the clips in two halves that
share no participant or session and writes, per half, the crops index to train a copy of the reader on (that half, four
times, plus the LRS3 dev clips the trainer scores) and the list of clips it reads afterwards (the other half).
``rows`` turns what the copies read into a ``--prepared-rows`` directory for train_vallr_clean.py. Sentences of four or
more words that also occur in the check set (batch 0001) are left out.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from CompetitiveWordDecoder.evaluate_vallr_qwen import vallr_prompt, words

CHECK = Path("datasets/seamless-interaction/prepared/batch0001-faces")


def groups(clip_ids: list[str]) -> list[list[str]]:
    """Clip ids joined whenever they share a session or a participant (.../V00_S0030_I00000126_P0045/0000)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x
    session = lambda c: c.split("/")[-2].split("_")[1]
    for c in clip_ids:
        parent[find(session(c))] = find(c.split("/")[-2].rsplit("_", 1)[1])
    found = defaultdict(list)
    for c in clip_ids:
        found[find(session(c))].append(c)
    return sorted(found.values(), key=lambda g: (-len(g), g[0]))


def halves(clip_ids: list[str]) -> tuple[list[str], list[str]]:
    result = ([], [])
    for group in groups(clip_ids):
        min(result, key=len).extend(group)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("folds", "rows"))
    parser.add_argument("--index", type=Path, default=Path("datasets/lrs3/aligned-plus-seamless/index.jsonl"))
    parser.add_argument("--work", type=Path, required=True, help="fold0/ and fold1/ are kept here")
    parser.add_argument("--base", type=Path, default=Path("datasets/decoder-training/matched-noise-headC-20261126"))
    parser.add_argument("--base-rows", type=int, default=8000, help="LRS3 rows kept so that the decoder does not forget them")
    parser.add_argument("--validation", type=int, default=600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.step == "folds":
        index = [json.loads(line) for line in args.index.open()]
        clips = {r["clip_id"]: r for r in index if r["clip_id"].startswith("seamless:")}
        dev = [r for r in index if r["split"] == "dev"]
        parts = halves(list(clips))
        for k in (0, 1):
            folder = args.work / f"fold{k}"
            folder.mkdir(parents=True, exist_ok=True)
            save = lambda name, rows: (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
            save("index.jsonl", dev + [clips[c] for c in parts[k]] * 4)
            save("unseen.jsonl", [clips[c] for c in parts[1 - k]])
            print(f"fold{k}: trains on {len(parts[k])} clips, reads {len(parts[1 - k])}")
        return
    text = lambda t: " ".join(words(t))
    check = {text(json.loads(line)["transcript"]) for path in CHECK.glob("0*/index.jsonl") for line in path.open()}
    made, dropped = {}, 0
    for k in (0, 1):
        for row in map(json.loads, (args.work / f"fold{k}/paths.jsonl").open()):
            target, phones = text(" ".join(row["reference_words"])), row["phone_hypotheses"][0]["phones"]
            if len(target.split()) > 3 and target in check:
                dropped += 1
            elif target and len(phones) >= 3:
                made[row["clip_id"]] = {"prompt": vallr_prompt(phones), "target": target, "unknown_words": 0,
                                        "clip_id": row["clip_id"], "input_kind": "reader_errors"}
    held = []
    for group in reversed(groups(list(made))):  # whole small groups of people
        if len(held) >= args.validation:
            break
        held += group
    validation = [made.pop(c) for c in held]
    rng = random.Random(0)
    base = [json.loads(line) for line in (args.base / "train.jsonl").open()]
    train = list(made.values()) + rng.sample(base, args.base_rows)
    rng.shuffle(train)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", validation)):
        (args.output / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts = {"reader_rows": len(made), "lrs3_rows": args.base_rows, "validation_rows": len(validation), "check_sentences_dropped": dropped}
    (args.output / "metadata.json").write_text(json.dumps(counts | {"work": str(args.work), "base": str(args.base)}, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
