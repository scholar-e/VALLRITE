"""Our own face + lip phone model, trained from scratch on LRS3 with human transcripts (no other lip reader involved).

Two Conv3D/ResNet-18 branches (whole face, mouth crop; face_lip_crops.py), joined per frame, a conformer, phone CTC.
In training each clip is shown with both branches, the mouth alone or the face alone, so one model answers for all
three. With one-stream crops (face_lip_crops.py --aligned-faces) the stream takes the mouth's place, so --init from a
two-stream run starts it as a trained lip reader; --view picks the face, the mouth cut out of it, or both. --windows adds training clips cropped from
the videos as they are read (face_windows.py). --timing adds a second loss: which phone, or silence, each frame shows. Dev clips come from talks that are never trained on. Reports greedy phone error rate (PER) per input.

--encoder starts from a lip encoder pretrained on video without transcripts (BRAVEn): the mouth goes through it and, with
--view both, our own face branch (--init, a face-only run) is added through a layer that starts at zero.

Resumable: OUTPUT/last.pt; a PAUSE file in OUTPUT stops the run after saving. The first pass goes from short clips to
long ones, since CTC from scratch does not start on long clips.
"""
import argparse
import json
import logging
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from VisualPhoneme.autoavsr_encoder import ConformerLayer, RelPositionalEncoding
from VisualPhoneme.data import PHONE_TO_ID, PHONEMES
from VisualPhoneme.evaluate_autoavsr_ctc import edit_counts
from VisualPhoneme.face_windows import crop_faces, read_frames
from VisualPhoneme.finetune_autoavsr_encoder import prepare_frames
from VisualPhoneme.model import AutoAvsrVisualFrontend
from VisualPhoneme.raven_encoder import RavenEncoder
from VisualPhoneme.thermal import ThermalGuard
from VisualPhoneme.train_autoavsr_phone_head import greedy_phones

SAVE_SECONDS = 600  # a heat stop kills the run without saving
LOGGER = logging.getLogger(__name__)
INPUTS = {"face+lip": (1, 1), "lip": (0, 1), "face": (1, 0)}
VIEWS = {"face": (0, 1), "mouth": (0, 1), "both": (1, 1)}  # of an aligned face; one model per view
MOUTH = (..., slice(44, 132), slice(22, 110))  # the centre 88x88 of the mouth crop within the centre 132x132 of the face


class FaceLipPhones(nn.Module):
    def __init__(self, width: int = 384, layers: int = 8, heads: int = 6, dropout: float = 0.1,
                 view: str | None = None, outputs: int = 1, timing: bool = False):
        super().__init__()
        self.view, self.outputs = view, outputs
        self.frontends = nn.ModuleList(AutoAvsrVisualFrontend() for _ in range(2))  # face, lip
        self.project = nn.ModuleList(nn.Sequential(nn.Linear(512, width), nn.LayerNorm(width)) for _ in range(2))
        self.missing = nn.Parameter(torch.zeros(2, width))
        self.join = nn.Linear(2 * width, width)
        self.positions, self.dropout = RelPositionalEncoding(width), nn.Dropout(dropout)
        self.layers = nn.ModuleList(ConformerLayer(width, heads, 4 * width, 31, dropout) for _ in range(layers))
        self.norm, self.phones = nn.LayerNorm(width), nn.Linear(width, outputs * (len(PHONEMES) + 1))
        self.timing = nn.Linear(width, len(PHONEMES) + 1) if timing else None  # training only; 0 is silence

    def branch(self, i: int, video: torch.Tensor, shown: torch.Tensor) -> torch.Tensor:
        return torch.where(shown[:, i, None, None], self.project[i](self.frontends[i](video)), self.missing[i])

    def load_start(self, path: Path) -> None:
        """Weights of another run; if it had one output per frame, each of ours starts as a copy (same greedy phones)."""
        weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
        for name in ("phones.weight", "phones.bias"):
            copies = len(self.get_parameter(name)) // len(weights[name])
            weights[name] = torch.cat([weights[name]] * copies)
        if self.timing:  # new, unless the other run had it
            weights = {f"timing.{k}": v for k, v in self.timing.state_dict().items()} | weights
        self.load_state_dict(weights)

    @torch.no_grad()
    def share_second(self) -> None:
        """Start the first branch as a copy of the second; the join gives each half the weight the second had."""
        for part in (self.frontends, self.project):
            part[0].load_state_dict(part[1].state_dict())
        half = self.missing.shape[1]
        self.join.bias += self.join.weight[:, :half] @ self.missing[0]
        self.join.weight[:] = self.join.weight[:, half:].repeat(1, 2) / 2

    def forward(self, video: torch.Tensor, lengths: torch.Tensor, shown: torch.Tensor, with_timing: bool = False):
        """video [batch, 2 or 1 (the second branch's), time, 1, size, size], shown [batch, 2] bool -> phone log probabilities [batch, outputs * time, 40]"""
        valid = torch.arange(video.shape[2], device=video.device)[None] < lengths[:, None]
        video = video * valid[:, None, :, None, None, None]
        first, second = video[:, 0], video[:, -1]
        if video.shape[1] == 1:
            first = first if self.view == "both" else None
            second = second if self.view == "face" else second[MOUTH]
        streams = [self.missing[0].expand(*valid.shape, -1) if first is None else self.branch(0, first, shown),
                   # both views of one batch only fit on the card when one branch is recomputed in the backward pass
                   checkpoint(self.branch, 1, second, shown, use_reentrant=False) if self.view == "both" and self.training
                   else self.branch(1, second, shown)]
        x, positions = self.positions(self.join(torch.cat(streams, -1)))
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, positions, valid)
        x = self.norm(x)
        phones = self.phones(x).float().unflatten(-1, (self.outputs, -1)).flatten(1, 2).log_softmax(-1)
        return (phones, self.timing(x).float()) if with_timing else phones


class PretrainedPhones(nn.Module):
    """Phones from a pretrained BRAVEn video encoder reading the mouth, with our face branch added to its input."""
    FACE_SCALE = 1e-3  # size (rms) of the mouth's input to the encoder; at scale 1 the face drowned the mouth

    def __init__(self, encoder: Path, view: str, face: Path | None = None, outputs: int = 1, drop: float = 0.2):
        super().__init__()
        state = torch.load(encoder, map_location="cpu", weights_only=True)
        width, depth = len(state["after_norm.weight"]), 1 + max(int(k.split(".")[1]) for k in state if k.startswith("encoders."))
        self.encoder = RavenEncoder(width, len(state["encoders.0.self_attn.pos_bias_u"]),
                                    len(state["encoders.0.feed_forward.w_1.weight"]), depth, True)
        self.encoder.load_state_dict(state)
        self.outputs, self.drop, self.face = outputs, drop, None
        if view == "both":
            self.face, self.join = AutoAvsrVisualFrontend(), nn.Linear(512, width)
            nn.init.zeros_(self.join.weight), nn.init.zeros_(self.join.bias)
            weights = torch.load(face, map_location="cpu", weights_only=True)["model"]
            start = "frontends.1."
            self.face.load_state_dict({k.removeprefix(start): v for k, v in weights.items() if k.startswith(start)})
        self.phones = nn.Linear(width, outputs * (len(PHONEMES) + 1))

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.modules():  # padded batches: keep the pretrained running statistics
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def rate(self, name: str, decay: float) -> float:
        """Share of the learning rate: less for the encoder's lower layers, all of it for our own parts."""
        if not name.startswith("encoder.") or name.startswith("encoder.after_norm"):
            return 1.0
        layer = int(name.split(".")[2]) + 1 if name.startswith("encoder.encoders.") else 0
        return decay ** (len(self.encoder.encoders) + 1 - layer)

    def forward(self, video: torch.Tensor, lengths: torch.Tensor, shown: torch.Tensor, with_timing: bool = False) -> torch.Tensor:
        valid = torch.arange(video.shape[2], device=video.device)[None] < lengths[:, None]
        video = video[:, -1] * valid[:, :, None, None, None]
        x = self.encoder.embed[0](self.encoder.frontend(video[MOUTH]))
        if self.face is not None:
            x = x + self.FACE_SCALE * self.join(self.face(video))
        x, positions = self.encoder.embed[1](x)
        for number, layer in enumerate(self.encoder.encoders, 1):
            y = layer(x, positions, valid)
            if self.training:  # drop whole layers per clip, the upper ones more often
                keep = 1 - self.drop * number / len(self.encoder.encoders)
                y = x + (y - x) * (torch.rand(len(x), 1, 1, device=x.device) < keep) / keep
            x = y
        return self.phones(self.encoder.after_norm(x)).float().unflatten(-1, (self.outputs, -1)).flatten(1, 2).log_softmax(-1)


def frame_phones(points: list, frames: int, reach: float = 0.1) -> np.ndarray:
    """Phone id of every video frame from audio alignment points [start, end, phone]: the nearest within ``reach`` s, else 0."""
    points = [((a + b) / 2, PHONE_TO_ID[p.rstrip("012")]) for a, b, p in points if p.rstrip("012") in PHONE_TO_ID]
    if not points:
        return np.full(frames, -100)
    times, ids = np.array([t for t, _ in points]), np.array([i for _, i in points])
    distance = np.abs((np.arange(frames)[:, None] + 0.5) / 25 - times)
    nearest = distance.argmin(1)
    return np.where(distance[np.arange(frames), nearest] <= reach, ids[nearest], 0)


def add_timing(rows: list[dict], labels: Path) -> int:
    """Give clips with an accepted audio alignment (audio-teacher-full-forced) their ``timing``; returns how many."""
    files = {"/".join(Path(r["source"]).with_suffix("").parts[-3:]): r["alignment"]
             for r in map(json.loads, labels.open()) if r["status"] == "accepted"}
    count = 0
    for row in rows:
        path = files.get(row["clip_id"].split(":")[1])
        if path:
            row["timing"] = frame_phones(json.loads(Path(path).read_text())["tiers"]["phones"]["entries"], row["frames"])
            count += 1
    return count


def window_rows(folder: Path, manifest: Path) -> tuple[list[dict], np.ndarray]:
    """Clips of face_windows.py, each with the ``window`` where its transforms start in the returned array."""
    rows, kept, transforms, total = {r["clip_id"]: r for r in map(json.loads, manifest.open())}, [], [], 0
    for path in sorted(folder.glob("shard-*[0-9].npz")):
        with np.load(path) as shard:
            starts = [0, *shard["ends"][:-1]]
            for clip_id, start in zip(shard["ids"].tolist(), starts):
                row = rows[clip_id]
                kept.append({"clip_id": clip_id, "talk": Path(row["video"]).parent.name, "split": "train", "video": row["video"],
                             "frame_start": row["frame_start"], "frames": row["frames"], "phonemes": row["phonemes"],
                             "window": total + int(start)})
            transforms.append(shard["transforms"])
            total += len(transforms[-1])
    return kept, np.concatenate(transforms)


class Clips(Dataset):
    def __init__(self, rows: list[dict], root: Path, augment: bool, transforms: np.ndarray | None = None,
                 videos: Path = Path("datasets/lrs3")):
        self.rows, self.root, self.augment, self.rng = rows, root, augment, None
        self.transforms, self.videos = transforms, videos

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        if "window" in row:
            cv2.setNumThreads(1)
            frames = crop_faces(read_frames(self.videos / row["video"], row["frame_start"], row["frames"]),
                                self.transforms[row["window"]:row["window"] + row["frames"]])[None]
        else:
            frames = np.load(self.root / row["crops"], allow_pickle=False)
        return self.item(frames, row, index)

    def item(self, frames: np.ndarray, row: dict, index: int):
        """uint8 [streams, time, size, size] -> what ``collate`` takes."""
        streams = []
        if self.augment:
            self.rng = self.rng or random.Random(torch.initial_seed())
            flip = self.rng.random() < 0.5  # the same for both branches
        margin = frames.shape[-1] // 12  # 96 -> 88, 144 -> 132
        size, half = frames.shape[-1] - margin, margin // 2
        for stream in frames:
            if self.augment:  # prepare_frames would flip each branch on its own
                top, left = self.rng.randint(0, margin), self.rng.randint(0, margin)
                stream = np.pad(stream[:, top:top + size, left:left + size], ((0, 0), (half, half), (half, half)))
                stream = stream[:, :, ::-1] if flip else stream
                stream = stream.copy()
                for _ in range(max(1, len(stream) // 50)):  # hide short stretches
                    span = self.rng.randint(0, 10)
                    start = self.rng.randint(0, max(0, len(stream) - span))
                    stream[start:start + span] = 0
            streams.append(prepare_frames(stream, None, size))
        return torch.stack(streams), torch.tensor([PHONE_TO_ID[p] for p in row["phonemes"]]), index, \
            torch.from_numpy(np.asarray(row.get("timing", np.full(row["frames"], -100)), dtype=np.int64))


def collate(items):
    videos, phones, indices, timing = zip(*items)
    lengths = torch.tensor([v.shape[1] for v in videos])
    batch = videos[0].new_zeros(len(videos), len(videos[0]), int(lengths.max()), *videos[0].shape[2:])
    for slot, video in enumerate(videos):
        batch[slot, :, :video.shape[1]] = video
    return batch, lengths, torch.cat(phones), torch.tensor([len(p) for p in phones]), list(indices), \
        nn.utils.rnn.pad_sequence(timing, batch_first=True, padding_value=-100)


def batches(rows: list[dict], frames: int, rng: random.Random | None) -> list[list[int]]:
    """Clips of similar length together, at most ``frames`` padded frames each; shuffled when ``rng`` is given."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["frames"] + (rng.uniform(0, 12) if rng else 0))
    result, current = [], []
    for i in order:
        if current and max([rows[j]["frames"] for j in current] + [rows[i]["frames"]]) * (len(current) + 1) > frames:
            result.append(current)
            current = []
        current.append(i)
    return result + [current]


@torch.inference_mode()
def evaluate(model: FaceLipPhones, rows: list[dict], root: Path, frames: int, inputs: dict) -> dict[str, list[int]]:
    """Phone edits of every clip, per input."""
    model.eval()
    edits = {name: [0] * len(rows) for name in inputs}
    for video, lengths, _, _, indices, _ in DataLoader(Clips(rows, root, False), batch_sampler=batches(rows, frames, None),
                                                    collate_fn=collate, num_workers=2):
        video, lengths = video.cuda(), lengths.cuda()
        for name in inputs:
            shown = torch.tensor(inputs[name], device="cuda").bool().expand(len(video), 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(video, lengths, shown).cpu()
            for slot, i in enumerate(indices):
                reference = [PHONE_TO_ID[p] for p in rows[i]["phonemes"]]
                edits[name][i] = sum(edit_counts(reference, greedy_phones(out[slot, :int(lengths[slot]) * model.outputs])))
    model.train()
    return edits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("datasets/lrs3/aligned-face-crops"))
    parser.add_argument("--windows", type=Path, help="face_windows.py output: more training clips")
    parser.add_argument("--manifest", type=Path, default=Path("datasets/lrs3/manifests/fan/pretrain-segments-all.jsonl"),
                        help="the manifest --windows was made from")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=30)
    parser.add_argument("--timing", type=Path, help="labels.jsonl of AudioPhonemeLabeler: adds the frame loss")
    parser.add_argument("--outputs", type=int, default=1, help="phone outputs per video frame")
    parser.add_argument("--pause-after", type=int, help="stop and save after this pass; run again without it to go on")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-minutes", type=float, required=True, help="stop and save after this long (resumable)")
    parser.add_argument("--frames", type=int, default=2400, help="padded frames per batch")
    parser.add_argument("--max-clip", type=int, default=400, help="longer training clips are left out")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--overfit", type=int, help="wiring check: train and score on this many clips, no augmentation")
    parser.add_argument("--view", choices=VIEWS, help="needed for one-stream crops")
    parser.add_argument("--init", type=Path, help="start from the weights of this last.pt")
    parser.add_argument("--encoder", type=Path, help="pretrained BRAVEn video encoder to start from")
    parser.add_argument("--reader", type=Path, help="with --encoder: start from this mouth-only run's last.pt instead")
    parser.add_argument("--layer-decay", type=float, default=0.75, help="with --encoder: learning rate factor per layer down")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "run.log"), logging.StreamHandler()])
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in (args.crops / "index.jsonl").open()]
    transforms = None
    if args.windows:
        more, transforms = window_rows(args.windows, args.manifest)
        rows += more
    feasible = lambda r: r["frames"] >= len(r["phonemes"]) + sum(a == b for a, b in zip(r["phonemes"], r["phonemes"][1:]))
    train = [r for r in rows if r["split"] == "train" and r["frames"] <= args.max_clip and feasible(r)]
    dev = [r for r in rows if r["split"] == "dev"]
    assert not {r["talk"] for r in train} & {r["talk"] for r in dev}
    if args.timing:
        LOGGER.info("%d of %d training clips have phone timing", add_timing(train, args.timing), len(train))
    if args.overfit:
        train = dev = sorted(train, key=lambda r: r["frames"])[:args.overfit]
    phones = sum(len(r["phonemes"]) for r in dev)
    if args.encoder:
        assert args.view in ("mouth", "both") and not args.timing
        model = PretrainedPhones(args.encoder, args.view, args.init, args.outputs)
        if args.reader:
            weights = torch.load(args.reader, map_location="cpu", weights_only=True)["model"]
            missing, unexpected = model.load_state_dict(weights, strict=False)
            assert not unexpected and all(k.startswith(("face.", "join.")) for k in missing)
        model = model.cuda().train()
    else:
        model = FaceLipPhones(view=args.view, outputs=args.outputs, timing=bool(args.timing)).cuda().train()
    LOGGER.info("%d training clips (%.1f h), %d dev clips, %.1fM parameters", len(train),
                sum(r["frames"] for r in train) / 90000, len(dev), sum(p.numel() for p in model.parameters()) / 1e6)
    groups = {}
    for name, p in model.named_parameters():
        key = (0.03 if p.ndim > 1 else 0.0, model.rate(name, args.layer_decay) if args.encoder else 1.0)
        groups.setdefault(key, []).append(p)
    optimizer = torch.optim.AdamW([{"params": g, "weight_decay": decay, "share": share} for (decay, share), g in
                                   sorted(groups.items(), key=lambda item: -item[0][0])],
                                  lr=args.lr, betas=(0.9, 0.98), fused=True)
    per_pass = len(batches(train, args.frames, random.Random(0)))
    total, first, step, done, started, last = args.passes * per_pass, 0, 0, 0, time.monotonic(), args.output / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first, step, done = state["passes"], state["step"], state.get("done", 0)
        LOGGER.info("resumed after %d passes and %d batches", first, done)
    elif args.init and not args.encoder:
        model.load_start(args.init)
        if args.view == "both":
            model.share_second()
    assert len(np.load(args.crops / dev[0]["crops"], mmap_mode="r")) == (1 if args.view else 2)
    inputs = {args.view: VIEWS[args.view]} if args.view else INPUTS
    report = lambda scores: ", ".join(f"{name} {100 * sum(e) / phones:.2f}%" for name, e in scores.items())
    if (args.reader or args.init and not args.encoder) and not step:
        LOGGER.info("before training: dev PER %s", report(evaluate(model, dev, args.crops, args.frames, inputs)))
    choose = torch.tensor(list(inputs.values())).bool()

    def save(passes: int, batches_done: int) -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "passes": passes, "step": step,
                    "done": batches_done}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").rename(last)

    stop = False
    with ThermalGuard(args.output, True):
        for number in range(first, args.passes):
            rng = random.Random(f"{args.seed}/{number}")
            plan = batches(train, args.frames, rng)
            if number or args.init:
                rng.shuffle(plan)
            plan = plan[done:]  # a run stopped inside this pass goes on with the batches it has not seen
            losses, seen, clock = [], 0, time.monotonic()
            saved = clock
            for video, lengths, targets, sizes, _, timing in DataLoader(Clips(train, args.crops, not args.overfit, transforms), num_workers=args.workers,
                                                                batch_sampler=plan, collate_fn=collate, pin_memory=True):
                progress = min(1.0, step / total)
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * group.get("share", 1.0) * min(1, (step + 1) / args.warmup) * (0.02 + 0.49 * (1 + math.cos(math.pi * progress)))
                shown = choose[torch.multinomial(torch.tensor([0.5, 0.25, 0.25][:len(inputs)]), len(video), replacement=True)].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(video.cuda(non_blocking=True), lengths.cuda(), shown, bool(args.timing))
                out, timed = out if args.timing else (out, None)
                loss = nn.functional.ctc_loss(out.transpose(0, 1), targets.cuda(), lengths * args.outputs, sizes, zero_infinity=True)
                losses.append(loss.detach())
                if args.timing and (timing >= 0).any():
                    loss = loss + nn.functional.cross_entropy(timed.flatten(0, 1), timing.cuda().flatten())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                step += 1
                seen += int(lengths.sum())
                if step % 200 == 0:
                    LOGGER.info("pass %d step %d/%d loss %.3f, %.0f frames/s", number + 1, step, total,
                                torch.stack(losses[-200:]).mean(), seen / (time.monotonic() - clock))
                if time.monotonic() - saved > SAVE_SECONDS:
                    save(number, done + len(losses))
                    saved = time.monotonic()
            scores = evaluate(model, dev, args.crops, args.frames, inputs)
            LOGGER.info("pass %d: dev PER %s", number + 1, report(scores))
            with (args.output / "dev.jsonl").open("a") as out:
                out.write(json.dumps({"passes": number + 1, "step": step} |
                                     {name: sum(e) / phones for name, e in scores.items()}) + "\n")
            (args.output / "dev-clips.json").write_text(json.dumps(
                {"clip_ids": [r["clip_id"] for r in dev], "phones": [len(r["phonemes"]) for r in dev], "edits": scores}))
            done = 0
            save(number + 1, 0)
            if (args.output / "PAUSE").exists() or number + 1 == args.pause_after or time.monotonic() - started > 60 * args.max_minutes:
                LOGGER.info("stopped after pass %d; run again to go on", number + 1)
                stop = True
                break
    if not stop:
        LOGGER.info("finished %d passes", args.passes)


if __name__ == "__main__":
    main()
