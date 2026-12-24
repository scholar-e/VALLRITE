"""Voted multi-view hypotheses (VisualPhoneme/multiview_nbest.py, multiview_cross.py) as an N-best for direct_source.py.

Per sentence: the joint score (0.9 attention + 0.1 CTC) averaged over the views; with --second DIR=WEIGHT the order is
(1 - WEIGHT) x first model + WEIGHT x second model over the union of both pools. The combined score becomes the
"decoder" score (and the order), the last model's own score the "path" score, so the reranker sees both.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from VisualPhoneme.prepare_lrs3 import transcript_phones


def load(directory: Path, cross: str) -> dict[str, dict[str, float]]:
    table = {}
    for line in (directory / "views.jsonl").open():
        row = json.loads(line)
        scores = table[row["clip_id"]] = {}
        for h in row["hypotheses"]:
            score = 0.9 * np.mean(h["attention"]) + 0.1 * np.mean(h["ctc"])
            scores[h["text"]] = max(scores.get(h["text"], -np.inf), float(score))
    if cross:
        for line in (directory / cross).open():
            row = json.loads(line)
            for text, (attention, ctc) in row["texts"].items():
                table[row["clip_id"]].setdefault(text, 0.9 * attention + 0.1 * ctc)
    return table


def combine(first: dict[str, float], second: dict[str, float] | None, weight: float) -> list[dict]:
    if second is None:
        rows = [(score, score, text) for text, score in first.items()]
    else:  # a sentence one model cannot spell gets that model's worst score
        low = min(first.values()), min(second.values())
        rows = [((1 - weight) * first.get(t, low[0]) + weight * second.get(t, low[1]), second.get(t, low[1]), t)
                for t in {**first, **second}]
    return [{"score": s, "decoder": s, "path": p, "text": t} for s, p, t in sorted(rows, key=lambda r: (-r[0], r[2]))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, nargs="+", required=True, help="multiview_nbest output directories")
    parser.add_argument("--second", type=Path, nargs="*", default=[], help="the second model's, in the same order")
    parser.add_argument("--first-cross", default="", help="cross-score file name in the --first directories")
    parser.add_argument("--weight", type=float, default=0.2, help="weight of the second model")
    parser.add_argument("--keep", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert [r["text"] for r in combine({"a": -1.0, "b": -2.0}, {"b": -1.0, "c": -9.0}, 0.5)] == ["b", "a", "c"]
    assert not args.second or len(args.second) == len(args.first)
    with args.output.open("w") as out:
        for i, directory in enumerate(args.first):
            first = load(directory, args.first_cross)
            second = load(args.second[i], "cross.jsonl") if args.second else None
            assert second is None or first.keys() == second.keys(), directory
            for clip, scores in first.items():
                rows = combine(scores, second and second[clip], args.weight)[:args.keep]
                out.write(json.dumps({"clip_id": clip, "nbest": [
                    dict(r, phones=transcript_phones(r["text"])[0]) for r in rows]}) + "\n")


if __name__ == "__main__":
    main()
