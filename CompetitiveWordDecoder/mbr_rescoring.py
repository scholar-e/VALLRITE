"""Consensus (minimum Bayes risk) choice over the 60-path pool.

The pooled rescoring weights (fitted on test-select) turn each candidate's score into a posterior over the clip's
candidates, softmax(score / temperature). Instead of the top-scored sentence, pick the candidate with the lowest
expected word edit distance to the others under that posterior. The temperature (and the plain top-1 choice,
temperature 0) is chosen on test-select; test-report is scored once against the top-1 choice.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np

from CompetitiveWordDecoder import pooled_rescoring as pooled
from CompetitiveWordDecoder import posterior_rescoring as rescoring
from CompetitiveWordDecoder.train_vallr_clean import edit_distance

LOGGER = logging.getLogger(__name__)
TEMPERATURES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # 0 = plain top-1


def mbr_index(scores: np.ndarray, distances: np.ndarray, temperature: float) -> int:
    """Candidate minimising expected distance under softmax(scores / temperature); ties keep the earlier one."""
    if temperature == 0:
        return int(np.argmax(scores))
    finite = np.where(np.isfinite(scores), scores, -1e9) / temperature
    posterior = np.exp(finite - finite.max())
    return int(np.argmin(distances @ (posterior / posterior.sum())))


def prepare(clips: list[dict], weights: dict) -> list[tuple]:
    out = []
    for clip in clips:
        groups = clip["groups"]
        scores = np.array([rescoring.weighted_score(g, weights) for g in groups])
        distances = np.array([[edit_distance(a["words"], b["words"]) for b in groups] for a in groups], dtype=float)
        out.append((clip, scores, distances))
    return out


def picks(prepared: list[tuple], temperature: float) -> list[list[str]]:
    return [clip["groups"][mbr_index(scores, distances, temperature)]["words"] for clip, scores, distances in prepared]


def wer(clips: list[dict], chosen: list[list[str]]) -> float:
    return sum(edit_distance(c["reference"], p) for c, p in zip(clips, chosen)) / sum(len(c["reference"]) for c in clips)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-masked-20261106/best.pt"))
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102/test"))
    parser.add_argument("--lm9b", type=Path, nargs="+", required=True)
    parser.add_argument("--variant", default="decoder+sources", choices=pooled.VARIANTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s",
                        handlers=[logging.FileHandler(args.output / "mbr.log"), logging.StreamHandler()], force=True)
    posteriors = rescoring.phone_posteriors(args.head, args.features)
    lm = pooled.read_lm(args.lm9b)
    select, report = (pooled.load_half(half, posteriors, lm) for half in ("select", "report"))
    weights, _ = pooled.fit(select, pooled.VARIANTS[args.variant])
    LOGGER.info("weights fitted on test-select (%s): %s", args.variant, weights)
    select_ready, report_ready = prepare(select, weights), prepare(report, weights)
    select_wer = {t: wer(select, picks(select_ready, t)) for t in TEMPERATURES}
    for t, value in select_wer.items():
        LOGGER.info("temperature %s: test-select %.2f%%", t, 100 * value)
    best = min(TEMPERATURES, key=lambda t: (select_wer[t], t))
    chosen, top1 = picks(report_ready, best), picks(report_ready, 0.0)
    result = {"weights": weights, "test_select": select_wer, "temperature": best,
              "test_report_top1": wer(report, top1), "test_report_mbr": wer(report, chosen),
              "vs_top1": pooled.compare(report, chosen, top1)}
    LOGGER.info("temperature %s chosen on test-select; test-report top-1 %.2f%%, consensus %.2f%%; %s", best,
                100 * result["test_report_top1"], 100 * result["test_report_mbr"], result["vs_top1"])
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "test-report-selected.jsonl").open("w") as handle:
        for clip, words in zip(report, chosen):
            handle.write(json.dumps({"clip_id": clip["clip_id"], "reference": " ".join(clip["reference"]),
                                     "text": " ".join(words)}) + "\n")


if __name__ == "__main__":
    main()
