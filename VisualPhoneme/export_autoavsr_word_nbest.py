"""Auto-AVSR's word N-best from cached encoder features, mapped to dictionary phones.

For the reranker's agreement features (seamless_reranker.py --agreement): only the phone strings are used there.
Joint CTC/attention beam as evaluate_autoavsr_ctc.py --decoding joint, but on the cached encoder output.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from VisualPhoneme.autoavsr_decoding import joint_beam_search, load_autoavsr_joint
from VisualPhoneme.autoavsr_encoder import load_units
from VisualPhoneme.evaluate_autoavsr_ctc import normalize_words
from VisualPhoneme.prepare_lrs3 import transcript_phones
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/pretrained/autoavsr/LRS3_V_WER19.1/model.pth"))
    parser.add_argument("--units", type=Path,
                        default=Path("checkpoints/pretrained/autoavsr/tokens/unigram5000_units.txt"))
    parser.add_argument("--features", type=Path, nargs="+", required=True, help="cached split directories")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--limit", type=int, help="smoke test: first N clips of each split")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "run.log"), logging.StreamHandler()])
    units = load_units(args.units)
    model, decoder = (m.cuda().eval() for m in load_autoavsr_joint(args.checkpoint))
    with ThermalGuard(args.output, True), torch.inference_mode(), (args.output / "nbest.partial").open("w") as out:
        for directory in args.features:
            rows = [json.loads(line) for line in (directory / "index.jsonl").open()][:args.limit]
            features = np.load(directory / "features.npy", mmap_mode="r")
            for number, row in enumerate(rows):
                memory = torch.from_numpy(np.array(features[row["offset"]:row["offset"] + row["frames"]])).cuda().float()
                nbest = joint_beam_search(model.ctc_lo(memory).log_softmax(-1), memory, decoder, n_best=args.top_n)
                texts = [" ".join(normalize_words("".join(units[i] for i in ids).replace("▁", " ")))
                         for _, ids in nbest]
                out.write(json.dumps({"clip_id": row["clip_id"], "nbest": [
                    {"score": score, "text": text, "phones": transcript_phones(text)[0]}
                    for (score, _), text in zip(nbest, texts)]}) + "\n")
                if number % 500 == 0:
                    LOGGER.info("%s %d/%d", directory, number, len(rows))
    (args.output / "nbest.partial").rename(args.output / "nbest.jsonl")  # the finished file is the completion marker


if __name__ == "__main__":
    main()
