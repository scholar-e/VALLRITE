"""Cross-fitted comparison of the pooled rescoring systems over the whole test set.

Each system's weights are fitted on one test half and applied to the other, both ways, so every one of the 1,321
clips is scored by weights that never saw it. Systems are compared with a paired bootstrap over all clips, which
roughly halves the confidence interval of a single fit-on-select, score-on-report comparison.
"""
import argparse
import json
import logging
from pathlib import Path

from CompetitiveWordDecoder import multipath_decoder as multipath
from CompetitiveWordDecoder import pooled_rescoring as pooled
from CompetitiveWordDecoder import posterior_rescoring as rescoring
from CompetitiveWordDecoder.train_vallr_clean import edit_distance

LOGGER = logging.getLogger(__name__)
MULTIPATH = {"multipath_A": Path("checkpoints/decoder-qwen9b-multipath-20261204-eval/generations.jsonl"),
             "multipath_B": Path("checkpoints/decoder-qwen9b-multipath-real-20261204-eval/generations.jsonl")}
# system -> (features, multi-path generations or None, wide grid)
SYSTEMS = {"base": (pooled.VARIANTS["base"], None, False),
           "decoder+sources": (pooled.VARIANTS["decoder+sources"], None, False),
           "multipath_A": (pooled.VARIANTS["decoder+sources"] + ("multipath",), "multipath_A", False),
           "multipath_B": (pooled.VARIANTS["decoder+sources"] + ("multipath",), "multipath_B", False),
           "decoder+sources wide": (pooled.VARIANTS["decoder+sources"], None, True)}


def crossfit(halves: dict, features: tuple) -> tuple[list[dict], list[list[str]], dict]:
    """-> clips (select then report), each scored by weights fitted on the other half, and both weight sets."""
    weights = {half: pooled.fit(clips, features)[0] for half, clips in halves.items()}
    clips = halves["select"] + halves["report"]
    picked = pooled.chosen(halves["select"], weights["report"]) + pooled.chosen(halves["report"], weights["select"])
    return clips, picked, weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-masked-20261106/best.pt"))
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102/test"))
    parser.add_argument("--lm9b", type=Path, nargs="+", default=[
        Path("checkpoints/phone-attention-union60/lm-scores.jsonl"),
        Path("checkpoints/decoder-qwen9b-multipath-20261204-eval/lm-new.jsonl"),
        Path("checkpoints/decoder-qwen9b-multipath-real-20261204-eval/lm-new.jsonl")])
    parser.add_argument("--new-sources", nargs="+", metavar="NAME=PIPELINE",
                        help="replacement 9B pipelines for pool sources (headC, attention1, attention2): compare the "
                             "pool with them swapped in and with them added")
    parser.add_argument("--extra-base", nargs="*", default=[], metavar="NAME=PIPELINE",
                        help="more 9B pipelines added to the base pool before the comparison")
    parser.add_argument("--new-head", type=Path, help="head whose posteriors give ctc for the new pools")
    parser.add_argument("--seamless", nargs="+", metavar="NAME=FEATURES",
                        help="Seamless sets (pipelines' phones20/NAME, cached split FEATURES): compare fitting "
                             "decoder+sources on a test half with fitting on all sets alone and together with the half")
    parser.add_argument("--seamless-hypotheses", type=Path, default=Path("checkpoints/posterior-headC-20261106/phones20"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s",
                        handlers=[logging.FileHandler(args.output / "crossfit.log"), logging.StreamHandler()], force=True)
    posteriors = rescoring.phone_posteriors(args.head, args.features)
    lm = pooled.read_lm(args.lm9b)
    if args.new_sources:
        compare_pools(args, posteriors, lm)
        return
    if args.seamless:
        seamless_fit(args, posteriors, lm)
        return
    rescoring.COLUMNS["multipath"] = "multipath"
    rescoring.GRID["multipath"] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
    narrow = dict(rescoring.GRID)
    picks, result = {}, {}
    for name, (features, generations, wide) in SYSTEMS.items():
        rescoring.GRID.clear()
        rescoring.GRID.update(narrow | (pooled.WIDE if wide else {}))
        halves = {half: pooled.load_half(half, posteriors, lm) for half in ("select", "report")}
        if generations:
            outputs = {(r := json.loads(line))["clip_id"]: r["text"] for line in MULTIPATH[generations].open()}
            for clips in halves.values():
                multipath.add_multipath(clips, outputs, posteriors, lm)
        clips, picks[name], weights = crossfit(halves, features)
        words = sum(len(c["reference"]) for c in clips)
        result[name] = {"wer": sum(edit_distance(c["reference"], p) for c, p in zip(clips, picks[name])) / words,
                        "weights": weights}
        LOGGER.info("%s: cross-fitted WER %.2f%% %s", name, 100 * result[name]["wer"], weights)
    for new, old in (("decoder+sources", "base"), ("multipath_A", "decoder+sources"),
                     ("multipath_B", "decoder+sources"), ("decoder+sources wide", "decoder+sources")):
        result[f"{new} vs {old}"] = pooled.compare(clips, picks[new], picks[old])
        LOGGER.info("%s vs %s: %s", new, old, result[f"{new} vs {old}"])
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def compare_pools(args, posteriors: dict, lm: dict) -> None:
    """decoder+sources, cross-fitted, for the 60-path pool vs the pool with the new sources swapped in or added."""
    new = rescoring.phone_posteriors(args.new_head, args.features)
    old = dict(pooled.SOURCES) | {name: Path(path) for name, path in (item.split("=", 1) for item in args.extra_base)}
    replacements = {name: Path(path) for name, path in (item.split("=", 1) for item in args.new_sources)}
    assert set(replacements) <= set(old), replacements
    pools = {"pool": (old, posteriors), "swap": (old | replacements, new),
             "add": (old | {f"{name}-new": path for name, path in replacements.items()}, new)}
    picks, result = {}, {}
    for name, (sources, post) in pools.items():
        pooled.SOURCES.clear()
        pooled.SOURCES.update(sources)
        halves = {half: pooled.load_half(half, post, lm) for half in ("select", "report")}
        clips, picks[name], weights = crossfit(halves, pooled.VARIANTS["decoder+sources"])
        words = sum(len(c["reference"]) for c in clips)
        result[name] = {"sources": {k: str(v) for k, v in sources.items()},
                        "wer": sum(edit_distance(c["reference"], p) for c, p in zip(clips, picks[name])) / words,
                        "oracle": sum(min(g["errors"] for g in c["groups"]) for c in clips) / words,
                        "weights": weights}
        LOGGER.info("%s: cross-fitted WER %.2f%% oracle %.2f%% %s", name, 100 * result[name]["wer"],
                    100 * result[name]["oracle"], weights)
    for name in ("swap", "add"):
        result[f"{name} vs pool"] = pooled.compare(clips, picks[name], picks["pool"])
        LOGGER.info("%s vs pool: %s", name, result[f"{name} vs pool"])
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")

def seamless_fit(args, posteriors: dict, lm: dict) -> None:
    """decoder+sources on the pool (+ --extra-base), each test half scored by weights fitted on the other half,
    on Seamless alone, or on Seamless plus the other half."""
    pooled.SOURCES.update({name: Path(path) for name, path in (item.split("=", 1) for item in args.extra_base)})
    features = pooled.VARIANTS["decoder+sources"]
    halves = {half: pooled.load_half(half, posteriors, lm) for half in ("select", "report")}
    posteriors_by_split = {}
    seamless = []
    for name, directory in (item.split("=", 1) for item in args.seamless):
        if directory not in posteriors_by_split:
            posteriors_by_split[directory] = rescoring.phone_posteriors(args.head, Path(directory))
        seamless += pooled.load_half(name, posteriors_by_split[directory], lm, args.seamless_hypotheses)
    seamless_weights = pooled.fit(seamless, features)[0]
    words = sum(len(c["reference"]) for c in seamless)
    result = {"sources": {k: str(v) for k, v in pooled.SOURCES.items()}, "seamless_clips": len(seamless),
              "seamless_oracle": sum(min(g["errors"] for g in c["groups"]) for c in seamless) / words,
              "seamless_fitted_wer": sum(edit_distance(c["reference"], p) for c, p in
                                         zip(seamless, pooled.chosen(seamless, seamless_weights))) / words}
    LOGGER.info("Seamless: %d clips, oracle %.2f%%, fitted (in-sample) %.2f%%", len(seamless),
                100 * result["seamless_oracle"], 100 * result["seamless_fitted_wer"])
    other = {"select": "report", "report": "select"}
    fits = {"half": lambda half: halves[other[half]], "seamless": lambda half: seamless,
            "seamless+half": lambda half: seamless + halves[other[half]]}
    clips, picks = halves["select"] + halves["report"], {}
    words = sum(len(c["reference"]) for c in clips)
    for name, fitting in fits.items():
        weights = {half: pooled.fit(fitting(half), features)[0] for half in halves}
        picks[name] = sum((pooled.chosen(halves[half], weights[half]) for half in ("select", "report")), [])
        result[name] = {"wer": sum(edit_distance(c["reference"], p) for c, p in zip(clips, picks[name])) / words,
                        "weights": weights}
        LOGGER.info("fit on %s: cross-fitted WER %.2f%% %s", name, 100 * result[name]["wer"], weights)
    for name in ("seamless", "seamless+half"):
        result[f"{name} vs half"] = pooled.compare(clips, picks[name], picks["half"])
        LOGGER.info("%s vs half: %s", name, result[f"{name} vs half"])
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
