"""Real phone paths on training clips for the multi-path 9B decoder (option B).

Head C and both attention decoders were trained on these clips, so on clean features their paths are far better
than on test. Seeded Gaussian noise is added to the cached Auto-AVSR features of the chosen clips (the same noisy
features feed all three decoders, as at test time), with the scale calibrated so head C's greedy PER is near its
test value (~27%), each decoder with its own scale of one shared noise pattern. ``calibrate`` prints greedy PER
per decoder and noise scale on a few hundred clips; ``export`` writes
``{headC,attention1,attention2}/phone-hypotheses.jsonl`` (top 5 each, same beams as the test exports).
"""
import argparse
import json
import logging
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from CompetitiveWordDecoder.evaluate_vallr_qwen import words
from VisualPhoneme.train_autoavsr_phone_head import Split, build_head, evaluate
from VisualPhoneme.train_phone_attention import PhoneAttention, export
from VisualPhoneme.train_phone_attention import evaluate as attention_evaluate

LOGGER = logging.getLogger(__name__)
ATTENTION = {"attention1": Path("checkpoints/phone-attention-20261130/best.pt"),
             "attention2": Path("checkpoints/phone-attention-seed2-20261130/best.pt")}


def choose(rows: list[dict], count: int, seed: int) -> list[int]:
    """Distinct multi-word training transcripts not in the test set, shuffled."""
    excluded = {" ".join(words(json.loads(line)["transcript"]))
                for line in Path("datasets/lrs3/manifests/test.jsonl").read_text().splitlines()}
    seen, chosen = set(), []
    for index, row in enumerate(rows):
        text = " ".join(words(row["transcript"]))
        if len(text.split()) > 1 and text not in excluded and text not in seen:
            seen.add(text)
            chosen.append(index)
    random.Random(seed).shuffle(chosen)
    return chosen[:count]


def degrade(split: Split, indices: list[int], sigma: float, seed: int) -> None:
    generator = torch.Generator(device=split.features.device).manual_seed(seed)
    for index in indices:
        row = split.rows[index]
        block = split.features[row["offset"]:row["offset"] + row["frames"]]
        block += (sigma * torch.randn(block.shape, generator=generator, device=block.device)).to(block.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "export"))
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102/train"))
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-masked-20261106/best.pt"))
    parser.add_argument("--clips", type=int, default=10600)
    parser.add_argument("--sigma", type=float, nargs="+", default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.7],
                        help="calibrate: scales to try; export: one scale, or one per decoder (head C, attention 1, 2)")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s",
                        handlers=[logging.FileHandler(args.output / f"{args.mode}.log"), logging.StreamHandler()],
                        force=True)
    device = torch.device("cuda")
    split = Split(args.features, device)
    indices = choose(split.rows, args.clips, args.seed)
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    head = build_head(checkpoint["config"], split.features.shape[-1]).to(device)
    head.load_state_dict(checkpoint["head"])
    models = {"headC": head}
    for name, path in ATTENTION.items():
        models[name] = PhoneAttention(build_head(checkpoint["config"], split.features.shape[-1]),
                                      dropout=checkpoint["config"]["dropout"]).to(device)
        models[name].load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    sigmas = dict(zip(models, args.sigma if len(args.sigma) == 3 else [args.sigma[0]] * 3))
    span = lambda i: slice(split.rows[i]["offset"], split.rows[i]["offset"] + split.rows[i]["frames"])
    if args.mode == "calibrate":
        sample = indices[:400]
        clean = {i: split.features[span(i)].clone() for i in sample}
        for sigma in args.sigma:
            degrade(split, sample, sigma, args.seed)
            pers = {"headC": evaluate(head, split, sample)["greedy_per"]} | {
                name: attention_evaluate(models[name], split, sample)["attention_greedy_per"] for name in ATTENTION}
            LOGGER.info("sigma %.2f: greedy PER %s", sigma, {k: round(100 * v, 2) for k, v in pers.items()})
            for i, block in clean.items():
                split.features[span(i)] = block
        return
    # One noise pattern (same seed) for every decoder, scaled per decoder: each decoder memorised the training
    # clips to a different degree, so each needs its own scale to reach its test PER.
    clean = {i: split.features[span(i)].clone() for i in indices}
    metrics_path = args.output / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics.update(clips=len(indices), sigma=sigmas)
    beam = SimpleNamespace(beam=20, top_n=5, pre_beam=10, decode_ctc_weight=0.3)  # as the test exports
    for name, model in models.items():
        target = args.output / name / "phone-hypotheses.jsonl"
        if metrics.get(name, {}).get("sigma") == sigmas[name] and target.exists():
            continue  # already exported at this scale
        degrade(split, indices, sigmas[name], args.seed)
        (args.output / name).mkdir(exist_ok=True)
        if name == "headC":
            found = {k: v for k, v in evaluate(head, split, indices, beam=True, top_n=5, hypotheses_path=target).items()
                     if "per" in k}
        else:
            found = export(model, split, indices, args.output / name, beam)
        metrics[name] = {**found, "sigma": sigmas[name]}
        LOGGER.info("%s: %s", name, metrics[name])
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
        for i, block in clean.items():
            split.features[span(i)] = block


if __name__ == "__main__":
    main()
