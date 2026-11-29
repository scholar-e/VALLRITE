"""Learned reranker over the 50-path rescoring candidates.

Each distinct candidate sentence of a clip gets ~20 features: the hand-fitted rescoring's evidence (phone CTC fit,
ranker, word count, unknown words, 9B and 35B sentence scores) plus per-path, per-token and consensus terms. A
softmax over the clip's candidates (linear or a small MLP) is trained to minimise the expected word errors of its
choice, with L2.

Data: test-select only, with 10-fold cross-validation for choosing the model and L2. Nothing encoder-unseen and
in-domain exists outside the test set (validation and train clips were seen by the Auto-AVSR encoder: head C PER
15% there vs 27% on test, so their candidates would look nothing like test's). The hand-fitted grid is
cross-validated on the same folds for a fair comparison. With ``--report`` the chosen configuration is refitted on
all of test-select and test-report is scored once.
"""
import argparse
import json
import logging
import math
from pathlib import Path
import random

import torch
from torch import nn

from CompetitiveWordDecoder import posterior_rescoring as rescoring
from CompetitiveWordDecoder.train_vallr_clean import edit_distance
from VisualPhoneme.blank_losses import expected_phone_count

LOGGER = logging.getLogger(__name__)
RUN = Path("checkpoints/paths50-lm35b-20261128")
NAMES = ("ctc", "ctc_per_phone", "ranker", "best_path", "best_decoder", "log_paths", "log_rank", "words_count",
         "unknown", "lm9b", "lm35b", "lm9b_per_word", "lm35b_per_word", "phone_gap", "abs_phone_gap",
         "consensus_ranker", "consensus_ctc", "infeasible", "empty")
RELATIVE = {"ctc", "ranker", "best_path", "best_decoder", "lm9b", "lm35b"}  # log scores: minus the clip's best
CONFIGS = [(model, l2) for model in ("linear", "mlp") for l2 in (1e-4, 1e-3, 1e-2, 1e-1)]


def softmax(values: list[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    return [e / sum(exps) for e in exps]


def consensus(groups: list[dict], key: str) -> list[float]:
    """Expected normalised word distance to the other candidates, weighted by a softmax over ``key`` (MBR-style)."""
    weights = softmax([g[key] for g in groups])
    return [sum(w * edit_distance(g["words"], other["words"]) / max(len(g["words"]), len(other["words"]), 1)
                for w, other in zip(weights, groups)) for g in groups]


def clip_features(clip: dict, expected_phones: float) -> torch.Tensor:
    groups = clip["groups"]
    finite = [g["ctc"] for g in groups if math.isfinite(g["ctc"])] or [0.0]
    for g in groups:  # a sentence too long for the frames has ctc = -inf; clamp it and flag it
        g["infeasible"] = float(not math.isfinite(g["ctc"]))
        g["ctc_clamped"] = g["ctc"] if math.isfinite(g["ctc"]) else min(finite) - 20.0
    rows = {name: [] for name in NAMES}
    for g in groups:
        words = max(g["words_count"], 1)
        values = {"ctc": g["ctc_clamped"], "ctc_per_phone": g["ctc_clamped"] / max(g["phones"], 1),
                  "ranker": g["ranker"], "best_path": g["best_path"], "best_decoder": g["best_decoder"],
                  "log_paths": math.log(g["paths"]), "log_rank": math.log1p(g["first_index"]),
                  "words_count": g["words_count"], "unknown": g["unknown"], "lm9b": g["lm"], "lm35b": g["lm35b"],
                  "lm9b_per_word": g["lm"] / words, "lm35b_per_word": g["lm35b"] / words,
                  "phone_gap": g["phones"] - expected_phones, "abs_phone_gap": abs(g["phones"] - expected_phones),
                  "infeasible": g["infeasible"], "empty": float(not g["words"])}
        for name, value in values.items():
            rows[name].append(value)
    for name in RELATIVE:
        best = max(rows[name])
        rows[name] = [v - best for v in rows[name]]
    rows["consensus_ranker"] = consensus(groups, "ranker")
    rows["consensus_ctc"] = consensus(groups, "ctc_clamped")
    return torch.tensor([rows[name] for name in NAMES], dtype=torch.float32).T


def load_half(half: str, posteriors: dict, lm9b: dict, lm35b: dict) -> list[dict]:
    scores = [RUN / half / f"decode{i}" / "ranked" / "scores.jsonl" for i in range(10)]
    clips = rescoring.attach(rescoring.load_clips(scores), RUN / half / "phone-hypotheses.jsonl", posteriors, lm9b)
    for clip in clips:
        for g in clip["groups"]:
            g["lm35b"] = lm35b[" ".join(g["words"])] if g["words"] else 0.0
        logits = posteriors[clip["clip_id"]]
        expected = float(expected_phone_count(logits[:, None], torch.tensor([len(logits)]))[0])
        clip["x"] = clip_features(clip, expected)
        clip["errors"] = torch.tensor([float(g["errors"]) for g in clip["groups"]])
    return clips


def pad(clips: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(c["groups"]) for c in clips)
    x = torch.zeros(len(clips), width, len(NAMES))
    errors = torch.zeros(len(clips), width)
    mask = torch.zeros(len(clips), width, dtype=torch.bool)
    for i, c in enumerate(clips):
        n = len(c["groups"])
        x[i, :n], errors[i, :n], mask[i, :n] = c["x"], c["errors"], True
    return x, errors, mask


class Reranker(nn.Module):
    def __init__(self, model: str, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        features = len(NAMES)
        self.net = (nn.Linear(features, 1) if model == "linear"
                    else nn.Sequential(nn.Linear(features, 16), nn.Tanh(), nn.Linear(16, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)[..., 0]


def train(clips: list[dict], model: str, l2: float, steps: int = 400, seed: int = 0) -> Reranker:
    torch.manual_seed(seed)
    x, errors, mask = pad(clips)
    flat = x[mask]
    net = Reranker(model, flat.mean(0), flat.std(0).clamp_min(1e-6))
    words = sum(len(c["reference"]) for c in clips)
    optimiser = torch.optim.Adam(net.parameters(), lr=0.03)
    for _ in range(steps):
        probabilities = net(x).masked_fill(~mask, -math.inf).softmax(-1)
        loss = (probabilities * errors).sum() / words  # expected WER of the softmax choice
        loss = loss + l2 * sum((p ** 2).sum() for name, p in net.named_parameters() if "weight" in name)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return net.eval()


@torch.no_grad()
def choose(net: Reranker, clip: dict) -> dict:
    scores = net(clip["x"]).tolist()
    return max(zip(scores, clip["groups"]), key=lambda pair: (pair[0], -pair[1]["first_index"]))[1]


def errors_of(clips: list[dict], pick) -> int:
    return sum(pick(c)["errors"] for c in clips)


def folds(n: int, k: int = 10) -> list[list[int]]:
    order = list(range(n))
    random.Random(0).shuffle(order)
    return [order[i::k] for i in range(k)]


def cross_validate(clips: list[dict], grid_baseline: bool) -> dict:
    parts = folds(len(clips))
    words = sum(len(c["reference"]) for c in clips)
    result = {}
    for model, l2 in CONFIGS:
        total = 0
        for held in parts:
            held_set = set(held)
            net = train([c for i, c in enumerate(clips) if i not in held_set], model, l2)
            total += errors_of([clips[i] for i in held], lambda c: choose(net, c))
        result[f"{model}_l2={l2:g}"] = total / words
        LOGGER.info("CV %s l2=%g: %.2f%%", model, l2, 100 * total / words)
    if grid_baseline:
        for c in clips:  # the hand grid uses the 35B score, as in the selected 50-path system
            for g in c["groups"]:
                g["lm"], g["lm9b_saved"] = g["lm35b"], g["lm"]
        total = 0
        for held in parts:
            held_set = set(held)
            weights, _ = rescoring.fit([c for i, c in enumerate(clips) if i not in held_set],
                                       rescoring.FEATURES + ("lm",))
            total += errors_of([clips[i] for i in held], lambda c: rescoring.select(c["groups"], weights))
        for c in clips:
            for g in c["groups"]:
                g["lm"] = g.pop("lm9b_saved")
        result["hand_grid"] = total / words
        LOGGER.info("CV hand grid: %.2f%%", 100 * total / words)
    return result


def bootstrap(report: list[dict], picks: dict, previous: Path) -> dict:
    old = {r["clip_id"]: r["text"].split() for r in map(json.loads, previous.open())}
    diffs = [edit_distance(c["reference"], picks[c["clip_id"]]) - edit_distance(c["reference"], old[c["clip_id"]])
             for c in report]
    words = sum(len(c["reference"]) for c in report)
    rng = random.Random(0)
    boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / words for _ in range(10000))
    return {"difference": sum(diffs) / words, "ci95": [boots[250], boots[9750]],
            "better": sum(d < 0 for d in diffs), "worse": sum(d > 0 for d in diffs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-masked-20261106/best.pt"))
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102/test"))
    parser.add_argument("--no-grid-baseline", action="store_true", help="skip cross-validating the hand grid (slow)")
    parser.add_argument("--report", action="store_true", help="refit on all test-select and score test-report once")
    parser.add_argument("--limit", type=int, help="smoke test: use only the first N test-select clips")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "reranker.log"), logging.StreamHandler()])
    posteriors = rescoring.phone_posteriors(args.head, args.features)
    read = lambda path: {r["text"]: r["lm_logprob"] for r in map(json.loads, path.open())}
    lm9b, lm35b = read(RUN / "lm9b.jsonl"), read(RUN / "lm35b.jsonl")
    selection = load_half("select", posteriors, lm9b, lm35b)[:args.limit]
    LOGGER.info("%d test-select clips, %.1f candidates each", len(selection),
                sum(len(c["groups"]) for c in selection) / len(selection))
    result = {"features": NAMES, "cv_test_select": cross_validate(selection, not args.no_grid_baseline)}
    best = min((k for k in result["cv_test_select"] if k != "hand_grid"), key=result["cv_test_select"].get)
    model, l2 = best.split("_l2=")
    result["chosen"] = best
    LOGGER.info("chosen by cross-validation: %s", best)
    if args.report:
        net = train(selection, model, float(l2))
        if model == "linear":
            result["linear_weights"] = dict(zip(NAMES, net.net.weight[0].tolist()))
        report = load_half("report", posteriors, lm9b, lm35b)
        picks = {c["clip_id"]: choose(net, c)["words"] for c in report}
        words = sum(len(c["reference"]) for c in report)
        result["test_report"] = sum(edit_distance(c["reference"], picks[c["clip_id"]]) for c in report) / words
        result["vs_50path_hand_grid"] = bootstrap(report, picks, RUN / "rescored-n50-35b/test-report-selected.jsonl")
        result["vs_20path_9b"] = bootstrap(
            report, picks, Path("checkpoints/decoder-qwen9b-headC-20261126-pipeline/rescored/test-report-selected.jsonl"))
        with (args.output / "test-report-selected.jsonl").open("w") as handle:
            for c in report:
                handle.write(json.dumps({"clip_id": c["clip_id"], "text": " ".join(picks[c["clip_id"]]),
                                         "reference": " ".join(c["reference"])}) + "\n")
        LOGGER.info("test-report %.2f%%; vs 50-path hand grid %s", 100 * result["test_report"],
                    result["vs_50path_hand_grid"])
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
