"""Export five-best phone hypotheses from a trained Auto-AVSR phone head.

Writes the word-decoder input format (``phone-hypotheses.jsonl``) and PER
metrics for one cached feature split, optionally restricted to a row range
(the official test set is split into a selection half and a report half).
"""
import argparse
import json
from pathlib import Path

import torch

from VisualPhoneme.train_autoavsr_phone_head import Split, apply_unit_targets, build_head, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True, help="best.pt from the trainer")
    parser.add_argument("--features", type=Path, required=True, help="cached split directory")
    parser.add_argument("--rows", default=":", help="python slice over split rows, e.g. :660")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=5, help="phone paths kept per clip")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    split = Split(args.features, device)
    start, stop = (int(part) if part else None for part in args.rows.split(":"))
    indices = list(range(len(split.rows)))[start:stop]
    phones = tuple(checkpoint["phones"])
    apply_unit_targets(split.rows, phones)
    head = build_head(config, split.features.shape[-1]).to(device)
    head.load_state_dict(checkpoint["head"])
    metrics = evaluate(head, split, indices, beam=True,
                       hypotheses_path=args.output / "phone-hypotheses.jsonl", top_n=args.top_n,
                       phones=phones)
    metrics.update(head=str(args.head), head_step=checkpoint["step"], features=str(args.features),
                   rows=args.rows, top_n=args.top_n)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({key: metrics[key] for key in ("clips", "greedy_per", "beam_per",
                                                    "oracle_per_at_5")}))


if __name__ == "__main__":
    main()
