"""Cache frozen Auto-AVSR encoder features for phone-head training.

Writes ``<output>/<name>/features.npy`` (float16 [frames,768], clips
concatenated in manifest order) and ``index.jsonl`` (clip id, offset, frames,
phone ids). Inputs are 96x96 Auto-AVSR-style mouth crops (``npy-mouth`` rows)
or 144x144 aligned faces [1,frames,144,144], whose mouth part is cut out.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import torch

from VisualPhoneme.autoavsr_encoder import autoavsr_video_transform, load_autoavsr_ctc
from VisualPhoneme.data import PHONE_TO_ID
from VisualPhoneme.prepare_lrs3 import transcript_phones
from VisualPhoneme.atomic_io import atomic_write_text
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/pretrained/autoavsr/LRS3_V_WER19.1/model.pth"))
    parser.add_argument("--manifest", action="append", required=True,
                        help="NAME=PATH; repeat for several splits")
    parser.add_argument("--finetuned", type=Path,
                        help="finetune_autoavsr_encoder.py checkpoint loaded over --checkpoint")
    parser.add_argument("--layers", type=int, nargs="+",
                        help="cache these conformer blocks (1-based) as [frames,layers,768]")
    parser.add_argument("--data-root", type=Path, default=Path("datasets/lrs3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(filename)s:%(lineno)d %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.output / "cache.log"),
                                  logging.StreamHandler()], force=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.finetuned:
        from VisualPhoneme.finetune_autoavsr_encoder import load_finetuned_encoder
        encoder = load_finetuned_encoder(args.finetuned, args.checkpoint).to(device).eval()
    else:
        encoder = load_autoavsr_ctc(args.checkpoint).encoder.to(device).eval()
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.finetuned:
        checkpoint_hash += "+" + hashlib.sha256(args.finetuned.read_bytes()).hexdigest()
    with ThermalGuard(args.output, device.type == "cuda"), torch.inference_mode():
        for spec in args.manifest:
            name, path = spec.split("=", 1)
            path = Path(path)
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            destination = args.output / name
            destination.mkdir(exist_ok=True)
            # Drop the old index first: a crash below must not pair new features with it.
            for stale in ("source.json", "index.jsonl"):
                (destination / stale).unlink(missing_ok=True)
            total = sum(int(row["frames"]) for row in rows)
            features = np.lib.format.open_memmap(destination / "features.tmp.npy", mode="w+",
                                                 dtype=np.float16,
                                                 shape=(total, *([len(args.layers)] if args.layers else []),
                                                        encoder.width))
            offsets, offset = [], 0
            for row in rows:
                offsets.append(offset)
                offset += int(row["frames"])
            order = sorted(range(len(rows)), key=lambda index: rows[index]["frames"])
            started = time.monotonic()
            for start in range(0, len(order), args.batch_size):
                indices = order[start:start + args.batch_size]
                videos = [np.load(args.data_root / rows[index]["video"], allow_pickle=False) for index in indices]
                videos = [autoavsr_video_transform(torch.from_numpy(
                    v[0, :, 46:142, 24:120].copy() if v.ndim == 4 else v)) for v in videos]
                for index, video in zip(indices, videos):
                    if len(video) != int(rows[index]["frames"]):
                        raise ValueError(f"{rows[index]['clip_id']}: {len(video)} frames, "
                                         f"manifest says {rows[index]['frames']}")
                lengths = torch.tensor([len(video) for video in videos])
                batch = videos[0].new_zeros(len(videos), int(lengths.max()), *videos[0].shape[1:])
                for slot, video in enumerate(videos):
                    batch[slot, :len(video)] = video
                encoded = encoder(batch.to(device), lengths.to(device), args.layers).half().cpu().numpy()
                for slot, index in enumerate(indices):
                    features[offsets[index]:offsets[index] + int(lengths[slot])] = \
                        encoded[slot, :int(lengths[slot])]
            features.flush()
            del features
            (destination / "features.tmp.npy").rename(destination / "features.npy")
            atomic_write_text(destination / "index.jsonl", "".join(json.dumps({
                "clip_id": row["clip_id"], "offset": start, "frames": int(row["frames"]),
                "phone_ids": [PHONE_TO_ID[phone] for phone in  # a manifest without phones: dictionary phones
                              row.get("phonemes") or transcript_phones(row["transcript"])[0]],
                "transcript": row["transcript"],
            }) + "\n" for row, start in zip(rows, offsets)))
            atomic_write_text(destination / "source.json", json.dumps({
                "manifest": str(path), "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "checkpoint_sha256": checkpoint_hash, "clips": len(rows), "frames": total,
                "dtype": "float16", "width": encoder.width, "layers": args.layers,
            }, indent=2) + "\n")
            LOGGER.info("%s: %d clips, %d frames in %.0fs", name, len(rows), total,
                        time.monotonic() - started)


if __name__ == "__main__":
    main()
