"""Rescoring over pooled phone-path sets (head C CTC + two attention decoders, 20 paths each).

Every path set was decoded and ranked by the same 9B decoder. Adds two features that know which phone decoder a
candidate came from: ``sources`` (how many of the three decoders produced the sentence) and ``decoder`` (9B decoder
log probability summed over its paths, without the phone path scores, which come from different models). Variants
(feature sets x 9B / 35B sentence scorer) are fitted on test-select; only the test-select winner per scorer is
reported on test-report, compared with the 60-path pool without the new features.
"""
import argparse
import itertools
import json
import logging
from pathlib import Path
import random

import numpy as np

from CompetitiveWordDecoder import posterior_rescoring as rescoring
from CompetitiveWordDecoder.train_vallr_clean import edit_distance

LOGGER = logging.getLogger(__name__)
SOURCES = {"headC": Path("checkpoints/decoder-qwen9b-headC-20261126-pipeline"),
           "attention1": Path("checkpoints/phone-attention-20261130-pipeline9b"),
           "attention2": Path("checkpoints/phone-attention-seed2-20261130-pipeline9b")}
HYPOTHESES = Path("checkpoints/posterior-headC-20261106/phones20")
DROP_CAPPED = False  # seamless_reranker --drop-capped: leave out 9B generations that ran into the token cap
BASE = rescoring.FEATURES + ("lm",)
VARIANTS = {"base": BASE, "sources": BASE + ("sources",),
            "decoder": ("ctc", "decoder", "words", "unknown", "lm"),
            "decoder+sources": ("ctc", "decoder", "words", "unknown", "lm", "sources")}


# Wider ranges where the 2026-12-01 fit landed on an edge (decoder 5, sources 4, words -2, lm 1).
WIDE = {"decoder": rescoring.GRID["decoder"] + (7.5, 10.0), "sources": rescoring.GRID["sources"] + (6.0, 8.0),
        "words": (-4.0, -3.0) + rescoring.GRID["words"], "lm": rescoring.GRID["lm"] + (1.5, 2.0)}


def load_half(half: str, posteriors: dict, lm: dict, hypotheses: Path = HYPOTHESES) -> list[dict]:
    by_clip = {}
    for number, (name, run) in enumerate(SOURCES.items()):
        for chunk in range(4):
            for line in (run / "phones20" / half / f"decode{chunk}" / "ranked" / "scores.jsonl").read_text().splitlines():
                item = json.loads(line)
                if DROP_CAPPED and item["hit_generation_cap"]:
                    continue
                item.update(phone_rank=item["phone_rank"] + 20 * number + 5 * chunk, source=name)
                by_clip.setdefault(item["clip_id"], []).append(item)
    return rescoring.attach(by_clip, hypotheses / half / "phone-hypotheses.jsonl", posteriors, lm)


def read_lm(paths: list[Path]) -> dict:
    return {json.loads(line)["text"]: json.loads(line)["lm_logprob"]
            for path in paths for line in path.read_text().splitlines() if line.strip()}


def fit(clips: list[dict], features: tuple[str, ...]) -> tuple[dict, int]:
    """rescoring.fit, vectorised over the weight grid (same grid, same first-index tie-break)."""
    grid = np.array([v for v in itertools.product(*(rescoring.GRID[f] for f in features))
                     if any(w for f, w in zip(features, v) if f in ("ctc", "ranker", "decoder"))])
    total = np.zeros(len(grid), dtype=np.int64)
    for clip in clips:
        values = np.array([[g.get(rescoring.COLUMNS[f], 0.0) for f in features] for g in clip["groups"]])
        values = np.where(np.isfinite(values), values, -1e9)  # shortcut: an all-infeasible clip ties differently
        errors = np.array([g["errors"] for g in clip["groups"]])
        total += errors[np.argmax(values @ grid.T, axis=0)]  # argmax keeps the first (lowest first_index)
    best = int(np.argmin(total))
    return dict(zip(features, grid[best].tolist())), int(total[best])


def chosen(clips: list[dict], weights: dict) -> list[list[str]]:
    return [rescoring.select(c["groups"], weights)["words"] for c in clips]


def compare(clips: list[dict], new: list[list[str]], old: list[list[str]]) -> dict:
    diffs = [edit_distance(c["reference"], a) - edit_distance(c["reference"], b) for c, a, b in zip(clips, new, old)]
    words = sum(len(c["reference"]) for c in clips)
    rng = random.Random(0)
    boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / words for _ in range(10000))
    return {"difference": sum(diffs) / words, "ci95": [boots[250], boots[9750]],
            "better": sum(d < 0 for d in diffs), "worse": sum(d > 0 for d in diffs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-masked-20261106/best.pt"))
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102/test"))
    parser.add_argument("--lm9b", type=Path, nargs="+", required=True)
    parser.add_argument("--lm35b", type=Path, nargs="*", default=[])
    parser.add_argument("--wide", action="store_true", help="widen the edge-hitting weight ranges (WIDE)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s",
                        handlers=[logging.FileHandler(args.output / "pooled.log"), logging.StreamHandler()], force=True)
    if args.wide:
        rescoring.GRID.update(WIDE)
    posteriors = rescoring.phone_posteriors(args.head, args.features)
    result = {}
    scorers = {"9b": args.lm9b} | ({"35b": args.lm35b} if args.lm35b else {})
    for scorer, paths in scorers.items():
        lm = read_lm(paths)
        select, report = (load_half(half, posteriors, lm) for half in ("select", "report"))
        fits = {}
        for name, features in VARIANTS.items():
            weights, errors = fit(select, features)
            fits[name] = {"weights": weights, "select_wer": errors / sum(len(c["reference"]) for c in select)}
            LOGGER.info("%s %s: test-select %.2f%% %s", scorer, name, 100 * fits[name]["select_wer"], weights)
        winner = min(fits, key=lambda n: (fits[n]["select_wer"], list(VARIANTS).index(n)))
        words = sum(len(c["reference"]) for c in report)
        picked = chosen(report, fits[winner]["weights"])
        result[scorer] = {"variants": fits, "selected": winner,
                          "test_report_wer": sum(edit_distance(c["reference"], p) for c, p in zip(report, picked)) / words,
                          "oracle": sum(min(g["errors"] for g in c["groups"]) for c in report) / words}
        if scorer == "9b":
            baseline = chosen(report, fits["base"]["weights"])
            result["baseline_9b_base_report_wer"] = sum(
                edit_distance(c["reference"], p) for c, p in zip(report, baseline)) / words
        result[scorer]["vs_9b_base"] = compare(report, picked, baseline)
        LOGGER.info("%s: selected %s on test-select; test-report %.2f%%; vs 9B base pool %s", scorer, winner,
                    100 * result[scorer]["test_report_wer"], result[scorer]["vs_9b_base"])
        with (args.output / f"test-report-selected-{scorer}.jsonl").open("w") as handle:
            for clip, words_ in zip(report, picked):
                handle.write(json.dumps({"clip_id": clip["clip_id"], "reference": " ".join(clip["reference"]),
                                         "text": " ".join(words_)}) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
