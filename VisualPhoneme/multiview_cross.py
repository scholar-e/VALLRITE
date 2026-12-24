"""Score one model's multi-view hypotheses under another model (both from multiview_nbest.py).

Reads OWN/views.jsonl (the scoring model's views of each clip) and --texts OTHER/views.jsonl; writes OWN/--name with, per
clip, {"clip_id", "texts": {text: [mean attention, mean ctc]}} for the other model's sentences that the scoring model did
not propose, averaged over the scoring model's views. A sentence is spelled in the scoring model's word pieces with the
fewest pieces per word (its tokenizer model is not needed). Resumable.
"""
import argparse
import functools
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from VisualPhoneme.autoavsr_decoding import load_autoavsr_joint
from VisualPhoneme.autoavsr_encoder import autoavsr_video_transform, load_units
from VisualPhoneme.multiview_nbest import attention_scores, ctc_scores, make_views
from VisualPhoneme.raven_encoder import load_raven_joint
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)


def speller(units: list[str]):
    """word -> unit ids: fewest pieces, longer first pieces on a tie; None if the units cannot spell it."""
    index = {unit: i for i, unit in enumerate(units) if not unit.startswith("<")}

    @functools.lru_cache(maxsize=None)
    def best(rest: str):
        if not rest:
            return ()
        found = None
        for end in range(len(rest), 0, -1):
            if rest[:end] in index and (tail := best(rest[end:])) is not None:
                if found is None or len(tail) + 1 < len(found):
                    found = (index[rest[:end]], *tail)
        return found

    return lambda word: best("▁" + word.upper())


def self_check() -> None:
    spell = speller(["<blank>", "▁", "▁A", "▁AB", "B", "C", "BC", "<eos>"])
    assert spell("abc") == (3, 5) and spell("a") == (2,) and spell("x") is None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--raven", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--own", type=Path, required=True, help="the scoring model's multiview_nbest output directory")
    parser.add_argument("--texts", type=Path, required=True, help="the other model's views.jsonl")
    parser.add_argument("--name", default="cross.jsonl")
    parser.add_argument("--all", action="store_true", help="also score sentences the scoring model proposed itself "
                        "(a check of the spelling rule)")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    self_check()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    spell = speller(load_units(args.units))
    model, decoder = (m.cuda().eval() for m in (load_raven_joint if args.raven else load_autoavsr_joint)(args.checkpoint))
    video = {(r := json.loads(line))["clip_id"]: r["video"] for line in args.manifest.open()}
    own = {(r := json.loads(line))["clip_id"]: r for line in (args.own / "views.jsonl").open()}
    target = args.own / args.name
    lines = target.read_text().splitlines(keepends=True) if target.exists() else []
    if lines and not lines[-1].endswith("\n"):  # a killed run's half line
        lines.pop()
        target.write_text("".join(lines))
    done = {json.loads(line)["clip_id"] for line in lines}
    unspelled = 0
    with ThermalGuard(args.own, True), torch.inference_mode(), target.open("a", buffering=1) as out:
        for number, line in enumerate(args.texts.open()):
            other = json.loads(line)
            clip = other["clip_id"]
            if clip in done or clip not in own or number >= (args.limit or 10 ** 9):
                continue
            known = set() if args.all else {h["text"] for h in own[clip]["hypotheses"]}
            spelled = {}
            for text in dict.fromkeys(h["text"] for h in other["hypotheses"]):
                pieces = [spell(word) for word in text.split()]
                if text and text not in known:
                    if None in pieces:
                        unspelled += 1
                    else:
                        spelled[text] = [i for word in pieces for i in word]
            scores = {}
            if spelled:
                names, videos = make_views(np.load(args.data_root / video[clip], allow_pickle=False))
                batch = torch.stack([autoavsr_video_transform(torch.from_numpy(videos[names.index(name)]))
                                     for name, _ in own[clip]["views"]])
                encoded = []
                for part in batch.split(max(1, 4000 // batch.shape[1])):
                    with torch.autocast("cuda", dtype=torch.float16):
                        encoded.append(model.encoder(part.cuda(), torch.full((len(part),), part.shape[1]).cuda()))
                encoded = torch.cat(encoded).float()
                pool = list(spelled.values())
                attention = torch.stack([torch.cat([attention_scores(decoder, pool[i:i + 128], memory)
                                                    for i in range(0, len(pool), 128)]) for memory in encoded]).mean(0)
                ctc = torch.stack([ctc_scores(model.ctc_lo(memory).log_softmax(-1), pool) for memory in encoded]).mean(0)
                scores = {text: [round(a, 3), round(c, 3)]
                          for text, a, c in zip(spelled, attention.tolist(), ctc.tolist())}
            out.write(json.dumps({"clip_id": clip, "texts": scores}) + "\n")
            if number % 200 == 0:
                LOGGER.info("%d clips, %d sentences without a spelling", number, unspelled)
    LOGGER.info("done, %d sentences without a spelling", unspelled)


if __name__ == "__main__":
    main()
