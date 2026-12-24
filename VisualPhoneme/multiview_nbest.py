"""Auto-AVSR word hypotheses pooled over several crop views of a clip, each scored under every view.

A clip's crop variants (zoom, shift, mirror) give the frozen model different errors. Averaging the encoder output over
them is worse (their CTC spikes do not line up), and picking one view throws the others away. Here every view is decoded
on its own (joint CTC/attention beam) and every hypothesis of the pool is scored under every view, so that views vote
on whole sentences. No labels are used.

--raven reads a BRAVEn / USR 2.0 model instead (raven_encoder.py), --flare a FLARE model (flare_encoder.py). FLARE has no
CTC: its beam uses attention alone, its "ctc" is 0 and, with no confidence to rank variants by, --top must be 0.

Views: the crop as it is, the stabilised crop, its mirror image, then the --top variants (of pick_crop_geometry's 25,
plain and mirrored) that the frozen word CTC is most confident on.

OUTPUT/views.jsonl, one row per clip: "views" [[name, confidence]...], "hypotheses" [{"text", "attention": [per view],
"ctc": [per view], "beam": [the views whose beam ended with it]}...]. Joint score = 0.9 attention + 0.1 ctc.
Resumable: clips already in the file are skipped.
"""
import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from VisualPhoneme.autoavsr_decoding import AutoAvsrDecoder, joint_beam_search, load_autoavsr_joint
from VisualPhoneme.autoavsr_encoder import autoavsr_video_transform, load_units
from VisualPhoneme.evaluate_autoavsr_ctc import normalize_words
from VisualPhoneme.flare_encoder import load_flare_joint
from VisualPhoneme.pick_crop_geometry import GRID, warp
from VisualPhoneme.raven_encoder import load_raven_joint
from VisualPhoneme.stabilise_crops import stabilise
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)
CTC_WEIGHT = 0.1


def attention_scores(decoder: AutoAvsrDecoder, hypotheses: list[list[int]], memory: torch.Tensor) -> torch.Tensor:
    """Teacher-forced log probability of each unit sequence and its end mark; memory [time, width]."""
    eos = decoder.output_layer.out_features - 1
    length = max(map(len, hypotheses)) + 1
    inputs = torch.full((len(hypotheses), length), eos, device=memory.device)  # <sos> is <eos>
    targets = torch.full_like(inputs, -1)
    for i, ids in enumerate(hypotheses):
        inputs[i, 1:len(ids) + 1] = torch.tensor(ids, device=memory.device)
        targets[i, :len(ids) + 1] = torch.tensor(ids + [eos], device=memory.device)
    causal = torch.ones(length, length, dtype=torch.bool, device=memory.device).tril()[None]
    valid = torch.ones(1, 1, len(memory), dtype=torch.bool, device=memory.device)
    x, memory = decoder.embed(inputs), memory[None].expand(len(hypotheses), -1, -1)
    for layer in decoder.decoders:
        x = layer(x, causal, memory, valid)
    steps = decoder.output_layer(decoder.after_norm(x)).log_softmax(-1).gather(-1, targets.clamp_min(0)[..., None])
    return steps[..., 0].masked_fill(targets < 0, 0.0).sum(1)


def ctc_scores(log_ctc: torch.Tensor, hypotheses: list[list[int]]) -> torch.Tensor:
    lengths = torch.tensor([len(h) for h in hypotheses])
    flat = torch.tensor([i for h in hypotheses for i in h], dtype=torch.long)
    return -torch.nn.functional.ctc_loss(
        log_ctc[:, None].expand(-1, len(hypotheses), -1), flat.to(log_ctc.device),
        torch.full((len(hypotheses),), len(log_ctc)), lengths, blank=0, reduction="none")


def load_joint(args: argparse.Namespace):
    load = load_flare_joint if args.flare else load_raven_joint if args.raven else load_autoavsr_joint
    return (m.cuda().eval() for m in load(args.checkpoint))


def make_views(raw: np.ndarray, window: int = 8) -> tuple[list[str], list[np.ndarray]]:
    still = stabilise(raw, window)
    names, videos = ["raw", "still", "still-mirror"], [raw, still, still[:, :, ::-1].copy()]
    for params in GRID:
        if params == (1.0, 0, 0):
            continue  # the stabilised crop itself
        video = warp(still, *params)
        name = "z%g,%g,%g" % params
        names += [name, name + "-mirror"]
        videos += [video, video[:, :, ::-1].copy()]
    return names, videos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/pretrained/autoavsr/LRS3_V_WER19.1/model.pth"))
    parser.add_argument("--units", type=Path, default=Path("checkpoints/pretrained/autoavsr/tokens/unigram5000_units.txt"))
    parser.add_argument("--raven", action="store_true", help="--checkpoint is a BRAVEn or USR 2.0 model")
    parser.add_argument("--flare", action="store_true", help="--checkpoint is a converted FLARE model")
    parser.add_argument("--manifest", type=Path, required=True, help="rows with a 'video' .npy path under --data-root")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--rows", default=":", help="slice of the manifest, e.g. :800")
    parser.add_argument("--top", type=int, default=8, help="confident variants decoded besides the three fixed views")
    parser.add_argument("--n-best", type=int, default=20, help="hypotheses kept per view")
    parser.add_argument("--beam", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.flare and args.top:
        parser.error("--flare has no CTC confidence: use --top 0")
    weight = 0.0 if args.flare else CTC_WEIGHT
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "run.log"), logging.StreamHandler()])
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    units = load_units(args.units)
    model, decoder = load_joint(args)
    rows = [json.loads(line) for line in args.manifest.open()]
    rows = rows[slice(*(int(x) if x else None for x in args.rows.split(":")))]
    target = args.output / "views.jsonl"
    lines = target.read_text().splitlines(keepends=True) if target.exists() else []
    if lines and not lines[-1].endswith("\n"):  # a killed run's half line
        lines.pop()
        target.write_text("".join(lines))
    done = {json.loads(line)["clip_id"] for line in lines}
    worst = 0.0
    with ThermalGuard(args.output, True), torch.inference_mode(), target.open("a", buffering=1) as out:
        for number, row in enumerate(rows):
            if row["clip_id"] in done:
                continue
            names, videos = make_views(np.load(args.data_root / row["video"], allow_pickle=False))
            batch = torch.stack([autoavsr_video_transform(torch.from_numpy(v)) for v in videos])
            encoded = []
            for part in batch.split(max(1, 4000 // batch.shape[1])):
                with torch.autocast("cuda", dtype=torch.float16):
                    encoded.append(model.encoder(part.cuda(), torch.full((len(part),), part.shape[1]).cuda()))
            encoded = torch.cat(encoded).float()
            log_ctc = model.ctc_lo(encoded).log_softmax(-1)
            confidence = log_ctc.max(-1).values.mean(-1)
            views = [0, 1, 2] + (confidence[3:].topk(args.top).indices + 3).tolist()
            pool, beams = {}, []
            for v in views:
                nbest = joint_beam_search(log_ctc[v], encoded[v], decoder, args.beam, weight, args.n_best)
                beams.append({tuple(ids): score for score, ids in nbest})
                pool.update(dict.fromkeys(beams[-1]))
            pool = [list(ids) for ids in pool]
            attention = torch.stack([torch.cat([attention_scores(decoder, pool[i:i + 128], encoded[v])
                                                for i in range(0, len(pool), 128)]) for v in views])
            ctc = torch.stack([ctc_scores(log_ctc[v], pool) for v in views])
            if args.flare:
                ctc = torch.zeros_like(attention)
            joint = ((1 - weight) * attention + weight * ctc).tolist()
            for k, beam in enumerate(beams):  # self-check: the beam's own score of its hypotheses, recomputed
                worst = max([worst] + [abs(joint[k][i] - beam[tuple(ids)]) for i, ids in enumerate(pool)
                                       if tuple(ids) in beam])
            assert worst < 0.05, (row["clip_id"], worst)
            out.write(json.dumps({
                "clip_id": row["clip_id"], "views": [[names[v], round(float(confidence[v]), 4)] for v in views],
                "hypotheses": [{
                    "text": " ".join(normalize_words("".join(units[i] for i in ids).replace("▁", " "))),
                    "attention": [round(x, 3) for x in attention[:, h].tolist()],
                    "ctc": [round(x, 3) for x in ctc[:, h].tolist()],
                    "pieces": len(ids),
                    "beam": [k for k, beam in enumerate(beams) if tuple(ids) in beam]}
                    for h, ids in enumerate(pool)]}) + "\n")
            if number % 100 == 0:
                LOGGER.info("%d/%d clips, %d hypotheses, largest score difference %.4f", number, len(rows), len(pool), worst)
    LOGGER.info("done: %d clips", len(rows))


if __name__ == "__main__":
    main()
