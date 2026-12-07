"""Train a phone CTC head on cached, frozen Auto-AVSR encoder features.

Phase 2 of FUTURE_TRAINING_PLAN.md. Auto-AVSR trained on all of LRS3 trainval
and pretrain, so checkpoints are selected on the first half of the official
test set (``test-select``) and reported once on the second half
(``test-report``). Validation numbers use clips the encoder has seen and are
optimistic; they are reported only for continuity with the old 1,140-clip
development results.
"""
import argparse
from datetime import datetime, timezone
import json
import logging
import math
from collections import Counter
import re
from pathlib import Path
import signal
import time
import zlib

import numpy as np
import torch
from torch import nn

from VisualPhoneme.data import PHONEMES, ctc_prefix_beam_search
from VisualPhoneme.evaluate_autoavsr_ctc import edit_counts
from VisualPhoneme.atomic_io import atomic_save, atomic_write_text
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)
CLASSES = len(PHONEMES) + 1
VOWELS = ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW")
# CMUdict lexical stress on vowels (0 none, 1 primary, 2 secondary); consonants unchanged.
STRESSED_PHONES = tuple(f"{p}{s}" if p in VOWELS else p for p in PHONEMES
                        for s in (("0", "1", "2") if p in VOWELS else ("",)))


def stressed_targets(rows: list[dict]) -> int:
    """Replace each row's phone_ids with stressed ids; returns rows whose collapsed ids differ."""
    from VisualPhoneme.prepare_lrs3 import transcript_phones
    index = {phone: i + 1 for i, phone in enumerate(STRESSED_PHONES)}
    mismatches = 0
    for row in rows:
        stressed = [index[p] for p in transcript_phones(row["transcript"], keep_stress=True)[0]]
        collapsed = [PHONEMES.index(STRESSED_PHONES[i - 1].rstrip("012")) + 1 for i in stressed]
        mismatches += collapsed != row["phone_ids"]
        row["base_phone_ids"], row["phone_ids"] = row["phone_ids"], stressed
    return mismatches


def learn_phone_pieces(rows: list[dict], merges: int) -> tuple[tuple[str, ...], list[tuple[str, str]]]:
    """Byte-pair merges over each word's phones (pieces never cross words); returns the unit list.

    Units are the 39 phones then one ``A_B`` name per merge; pairs are the merges in order.
    """
    from VisualPhoneme.prepare_lrs3 import transcript_phones
    words = Counter(tuple(transcript_phones(word)[0]) for row in rows
                    for word in re.findall(r"[A-Za-z']+", row["transcript"]))
    words = Counter({word: count for word, count in words.items() if word})
    units, pairs = list(PHONEMES), []
    for _ in range(merges):
        counts = Counter()
        for word, count in words.items():
            for pair in zip(word, word[1:]):
                counts[pair] += count
        if not counts:
            break
        (left, right), _ = counts.most_common(1)[0]
        merged = f"{left}_{right}"
        units.append(merged)
        pairs.append((left, right))
        words = Counter({_merge(word, left, right, merged): count for word, count in words.items()})
    return tuple(units), pairs


def _merge(word: tuple, left: str, right: str, merged: str) -> tuple:
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == left and word[i + 1] == right:
            out.append(merged)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def piece_targets(rows: list[dict], units: tuple[str, ...], pairs: list[tuple[str, str]]) -> int:
    """Replace phone_ids with phone-piece ids (merges applied per word in learned order)."""
    from VisualPhoneme.prepare_lrs3 import transcript_phones
    index = {unit: i + 1 for i, unit in enumerate(units)}
    mismatches = 0
    for row in rows:
        pieces = []
        for word in re.findall(r"[A-Za-z']+", row["transcript"]):
            word = tuple(transcript_phones(word)[0])
            for left, right in pairs:
                word = _merge(word, left, right, f"{left}_{right}")
            pieces.extend(index[piece] for piece in word)
        expanded = [PHONEMES.index(p) + 1 for i in pieces for p in units[i - 1].split("_")]
        mismatches += expanded != row["phone_ids"]
        row["base_phone_ids"], row["phone_ids"] = row["phone_ids"], pieces
    return mismatches


def piece_pairs(units: tuple[str, ...]) -> list[tuple[str, str]]:
    """Recover the ordered merges behind a saved phone-piece unit list."""
    pairs = []
    for position in range(len(PHONEMES), len(units)):
        known = set(units[:position])
        parts = units[position].split("_")
        splits = [("_".join(parts[:cut]), "_".join(parts[cut:])) for cut in range(1, len(parts))]
        splits = [pair for pair in splits if pair[0] in known and pair[1] in known]
        if len(splits) != 1:
            raise ValueError(f"cannot recover the merge for unit {units[position]!r}")
        pairs.append(splits[0])
    return pairs


def apply_unit_targets(rows: list[dict], phones: tuple[str, ...]) -> int:
    """Convert cached phone targets to a saved head's units (stress or pieces); returns mismatches."""
    phones = tuple(phones)
    if phones == PHONEMES:
        return 0
    if phones == STRESSED_PHONES:
        return stressed_targets(rows)
    return piece_targets(rows, phones, piece_pairs(phones))


class PhoneHead(nn.Module):
    """Head emitting ``upsample`` CTC steps per video frame.

    ``layers=0`` is a per-frame linear head; otherwise a small pre-norm
    transformer (masked over padding) adds temporal context first.
    """

    def __init__(self, width: int = 768, upsample: int = 2, dropout: float = 0.1,
                 layers: int = 0, hidden: int = 256, input_dropout: float | None = None,
                 classes: int = CLASSES, feature_layers: int = 1):
        super().__init__()
        self.upsample, self.layers, self.classes = upsample, layers, classes
        # Learned softmax mix over cached encoder layers (input [batch,time,layers,width]).
        self.layer_logits = nn.Parameter(torch.zeros(feature_layers)) if feature_layers > 1 else None
        self.dropout = nn.Dropout(dropout if input_dropout is None else input_dropout)
        if layers:
            self.project = nn.Linear(width, hidden)
            self.context = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(hidden, 4, 4 * hidden, dropout, batch_first=True,
                                           norm_first=True),
                layers, enable_nested_tensor=False)
            width = hidden
        self.linear = nn.Linear(width, upsample * classes)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """[batch,time,width], frame lengths -> [batch,time*upsample,classes] log probs."""
        logits = self.linear(self.hidden(features, lengths))
        return logits.reshape(features.shape[0], -1, self.classes).log_softmax(-1)

    def hidden(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Per-frame states before the phone projection: [batch,time,hidden]."""
        if self.layer_logits is not None:
            features = (features * self.layer_logits.softmax(0)[:, None]).sum(2)
        x = self.dropout(features)
        if self.layers:
            padding = (torch.arange(x.shape[1], device=x.device)[None, :]
                       >= lengths.to(x.device)[:, None])
            x = self.context(self.project(x), src_key_padding_mask=padding)
        return x


class Split:
    """Cached features of one split, held on the training device."""

    def __init__(self, directory: Path, device: torch.device, rows: slice = slice(None)):
        self.rows = [json.loads(line) for line in
                     (directory / "index.jsonl").read_text().splitlines()][rows]
        self.features = torch.from_numpy(np.load(directory / "features.npy")).to(device)

    def batch(self, indices: list[int], upsample: int):
        rows = [self.rows[index] for index in indices]
        lengths = torch.tensor([row["frames"] for row in rows])
        features = self.features.new_zeros(len(rows), int(lengths.max()), *self.features.shape[1:])
        for slot, row in enumerate(rows):
            features[slot, :row["frames"]] = self.features[row["offset"]:row["offset"] + row["frames"]]
        targets = torch.tensor([phone for row in rows for phone in row["phone_ids"]])
        target_lengths = torch.tensor([len(row["phone_ids"]) for row in rows])
        return features.float(), lengths * upsample, targets, target_lengths


def append_extra(train: Split, directories: list[Path], held_out: int) -> tuple[list[int], list[int]]:
    """Append extra cached splits to ``train``; -> (trainable extra indices, held-out extra indices).

    Held-out clips are whole speakers (clip id minus its final segment) taken from the end of the extra rows."""
    start = len(train.rows)
    arrays = [np.load(directory / "features.npy", mmap_mode="r") for directory in directories]
    # one preallocated device tensor filled in chunks: torch.cat would hold old + extra + result at once
    merged = train.features.new_empty((train.features.shape[0] + sum(len(a) for a in arrays),
                                       *train.features.shape[1:]))
    offset = train.features.shape[0]
    merged[:offset] = train.features
    for directory, array in zip(directories, arrays):
        train.rows += [{**json.loads(line), "offset": json.loads(line)["offset"] + offset}
                       for line in (directory / "index.jsonl").read_text().splitlines()]
        for i in range(0, len(array), 1 << 20):
            chunk = torch.from_numpy(np.array(array[i:i + (1 << 20)]))
            merged[offset + i:offset + i + len(chunk)] = chunk.to(merged.device, merged.dtype)
        offset += len(array)
    train.features = merged
    indices = list(range(start, len(train.rows)))
    speaker = lambda i: train.rows[i]["clip_id"].rsplit("/", 1)[0]
    held, count = set(), 0
    for i in reversed(indices):
        if count >= held_out:
            break
        held.add(speaker(i))
        count += 1  # the rest of a started speaker joins too, so slightly more than held_out
    held_out_rows = [i for i in indices if speaker(i) in held]
    return [i for i in indices if speaker(i) not in held], held_out_rows


def build_head(config: dict, width: int) -> PhoneHead:
    """Rebuild a head from a saved trainer config (older configs lack newer keys)."""
    return PhoneHead(width, config["upsample"], config["dropout"], config.get("context_layers", 0),
                     config.get("hidden", 256), config.get("input_dropout"),
                     config.get("classes") or (len(STRESSED_PHONES) + 1 if config.get("stress") else CLASSES),
                     config.get("feature_layers", 1))


def time_mask(features: torch.Tensor, lengths: torch.Tensor, masks: int, width: int,
              generator: np.random.Generator) -> torch.Tensor:
    """Zero ``masks`` random spans of up to ``width`` frames per clip (training only)."""
    if not masks or not width:
        return features
    features = features.clone()
    for slot, length in enumerate(lengths.tolist()):
        for _ in range(masks):
            span = int(generator.integers(0, min(width, max(1, length // 5)) + 1))
            if span:
                start = int(generator.integers(0, length - span + 1))
                features[slot, start:start + span] = 0
    return features


def source_fold(clip_id: str, folds: int) -> int:
    """Deterministic fold of a clip's source video (``lrs3:split/video/clip``)."""
    return zlib.crc32(clip_id.split("/")[1].encode()) % folds


def greedy_phones(log_probabilities: torch.Tensor) -> list[int]:
    output, previous = [], None
    for index in log_probabilities.argmax(-1).tolist():
        if index != previous and index != 0:
            output.append(index)
        previous = index
    return output


@torch.inference_mode()
def evaluate(head: PhoneHead, split: Split, indices: list[int], beam: bool = False,
             hypotheses_path: Path | None = None, top_n: int = 5,
             phones: tuple[str, ...] = PHONEMES) -> dict:
    head.eval()
    totals = {"phones": 0, "substitutions": 0, "deletions": 0, "insertions": 0,
              "predicted_phones": 0, "blank_frames": 0, "emission_steps": 0}
    beam_edits = oracle_edits = base_edits = 0
    expand = [[]] + [[PHONEMES.index(p.rstrip("012")) + 1 for p in unit.split("_")] for unit in phones]
    handle = hypotheses_path.open("w") if hypotheses_path else None
    for start in range(0, len(indices), 64):
        chunk = indices[start:start + 64]
        features, lengths, _, _ = split.batch(chunk, head.upsample)
        log_probabilities = head(features, lengths // head.upsample).cpu()
        for slot, index in enumerate(chunk):
            row = split.rows[index]
            path = log_probabilities[slot, :int(lengths[slot])]
            hypothesis = greedy_phones(path)
            substitutions, deletions, insertions = edit_counts(row["phone_ids"], hypothesis)
            totals["phones"] += len(row["phone_ids"])
            totals["substitutions"] += substitutions
            totals["deletions"] += deletions
            totals["insertions"] += insertions
            totals["predicted_phones"] += len(hypothesis)
            if "base_phone_ids" in row:  # stress/piece units: also score as plain phones
                base_edits += sum(edit_counts(row["base_phone_ids"], [b for i in hypothesis for b in expand[i]]))
            totals["blank_frames"] += int((path.argmax(-1) == 0).sum())
            totals["emission_steps"] += len(path)
            if beam:
                candidates = ctc_prefix_beam_search(path.double(), beam_width=64, top_n=top_n,
                                                    token_top_k=12)
                errors = [sum(edit_counts(row["phone_ids"], sequence)) for sequence, _ in candidates]
                beam_edits += errors[0]
                oracle_edits += min(errors[:5])
                if handle:
                    handle.write(json.dumps({
                        "clip_id": row["clip_id"],
                        "reference_phones": [phones[i - 1] for i in row["phone_ids"]],
                        "reference_words": row["transcript"].split(),
                        "phone_hypotheses": [
                            {"rank": rank, "phones": [phones[i - 1] for i in sequence],
                             "ctc_log_score": score}
                            for rank, (sequence, score) in enumerate(candidates, 1)],
                    }) + "\n")
    if handle:
        handle.close()
    head.train()
    edits = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    result = {**totals, "clips": len(indices), "greedy_per": edits / totals["phones"],
              "blank_rate": totals["blank_frames"] / totals["emission_steps"]}
    if phones != PHONEMES:
        result["phone_greedy_per"] = base_edits / sum(
            len(split.rows[i]["base_phone_ids"]) for i in indices)
    if beam:
        result.update(beam_per=beam_edits / totals["phones"],
                      oracle_per_at_5=oracle_edits / totals["phones"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102"))
    parser.add_argument("--validation-manifest", type=Path,
                        default=Path("datasets/lrs3/manifests/autoavsr/validation.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upsample", type=int, choices=(1, 2), default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--context-layers", type=int, default=0,
                        help="transformer layers before the phone projection (0: linear head)")
    parser.add_argument("--hidden", type=int, default=256, help="context transformer width")
    parser.add_argument("--input-dropout", type=float, help="dropout on encoder features (default: --dropout)")
    parser.add_argument("--time-masks", type=int, default=0, help="masked spans per training clip")
    parser.add_argument("--time-mask-width", type=int, default=10, help="maximum masked span in frames")
    parser.add_argument("--folds", type=int, default=1, help="source-video folds for cross-fitting")
    parser.add_argument("--held-out-fold", type=int, help="train without this fold's clips")
    parser.add_argument("--stress", action="store_true",
                        help="CMUdict stress-marked vowels as separate classes (69 phones)")
    parser.add_argument("--phone-pieces", type=int, default=0,
                        help="learn N within-word phone-piece merges and train on those units")
    parser.add_argument("--extra-train", type=Path, nargs="*", default=[],
                        help="more cached-feature split dirs (index.jsonl + features.npy), e.g. encoder-unseen video")
    parser.add_argument("--extra-fraction", type=float, default=0.0,
                        help="share of each batch drawn from --extra-train (0: sample all rows uniformly)")
    parser.add_argument("--extra-held-out", type=int, default=300,
                        help="extra clips held out (whole speakers) for an extra-data PER")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--max-minutes", type=float, default=60)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(filename)s:%(lineno)d %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.output / "train.log"),
                                  logging.StreamHandler()], force=True)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = Split(args.features / "train", device)
    test = Split(args.features / "test", device)
    validation = Split(args.features / "validation", device)
    phones = PHONEMES
    if args.phone_pieces:
        phones, pairs = learn_phone_pieces(train.rows, args.phone_pieces)
        for name, split in (("train", train), ("test", test), ("validation", validation)):
            LOGGER.info("phone-piece targets %s: %d of %d rows differ from cached phones when expanded",
                        name, piece_targets(split.rows, phones, pairs), len(split.rows))
    elif args.stress:
        phones = STRESSED_PHONES
        for name, split in (("train", train), ("test", test), ("validation", validation)):
            LOGGER.info("stress targets %s: %d of %d rows differ from cached phones when collapsed",
                        name, stressed_targets(split.rows), len(split.rows))
    half = len(test.rows) // 2
    selection, report = list(range(half)), list(range(half, len(test.rows)))
    coverage = {json.loads(line)["clip_id"]: json.loads(line)["pronunciation_coverage"]
                for line in args.validation_manifest.read_text().splitlines()}
    trainable = list(range(len(train.rows)))
    if args.held_out_fold is not None:
        trainable = [i for i, row in enumerate(train.rows)
                     if source_fold(row["clip_id"], args.folds) != args.held_out_fold]
    extra, extra_held_out = append_extra(train, args.extra_train, args.extra_held_out)
    base = list(trainable)  # LRS3 rows, for --extra-fraction batches
    trainable += extra
    eligible = [i for i, row in enumerate(validation.rows) if coverage[row["clip_id"]] >= 0.95]
    config = {**{key: str(value) if isinstance(value, Path) else
                 [str(v) for v in value] if isinstance(value, list) else value
                 for key, value in vars(args).items()},
              "classes": len(phones) + 1,
              "feature_layers": train.features.shape[1] if train.features.ndim == 3 else 1,
              "train_clips": len(trainable), "extra_train_clips": len(extra),
              "extra_held_out_clips": len(extra_held_out), "test_select_clips": len(selection),
              "test_report_clips": len(report),
              "test_split": "official test manifest order: first half selects, second half reports",
              "validation_eligible_clips": len(eligible),
              "validation_eligible_phones": sum(len(validation.rows[i]["phone_ids"]) for i in eligible)}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    LOGGER.info("Config: %s", config)

    head = build_head(config, train.features.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    warmup = max(1, args.steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(step, args.steps) / args.steps))))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    history, best = [], None
    started = time.monotonic()
    with ThermalGuard(args.output, device.type == "cuda"):
        for step in range(1, args.steps + 1):
            if (stopping or Path("PAUSE").exists() or (args.output / "PAUSE").exists()
                    or time.monotonic() - started > args.max_minutes * 60):
                LOGGER.warning("Stopped at step %d before the planned %d; run is incomplete",
                               step - 1, args.steps)
                step -= 1  # this step never ran
                break
            if args.extra_fraction:
                count = round(args.extra_fraction * args.batch_size)
                indices = ([base[i] for i in generator.choice(len(base), args.batch_size - count, replace=False)]
                           + [extra[i] for i in generator.choice(len(extra), count, replace=False)])
            else:
                indices = [trainable[i] for i in
                           generator.choice(len(trainable), args.batch_size, replace=False).tolist()]
            features, lengths, targets, target_lengths = train.batch(indices, args.upsample)
            features = time_mask(features, lengths // args.upsample, args.time_masks,
                                 args.time_mask_width, generator)
            log_probabilities = head(features, lengths // args.upsample)
            loss = ctc(log_probabilities.transpose(0, 1), targets, lengths, target_lengths)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            if step % args.eval_every == 0 or step == args.steps:
                selected = evaluate(head, test, selection, phones=phones)
                record = {"step": step, "loss": loss.item(), "test_select": selected,
                          "seconds": time.monotonic() - started}
                if extra_held_out:
                    record["extra_held_out_greedy_per"] = evaluate(head, train, extra_held_out, phones=phones)["greedy_per"]
                history.append(record)
                LOGGER.info("step %d loss %.3f test-select greedy PER %.2f%% blank %.1f%%%s%s",
                            step, loss.item(), 100 * selected["greedy_per"],
                            100 * selected["blank_rate"],
                            f" phone PER {100 * selected['phone_greedy_per']:.2f}%"
                            if "phone_greedy_per" in selected else "",
                            f" extra held-out PER {100 * record['extra_held_out_greedy_per']:.2f}%"
                            if extra_held_out else "")
                if best is None or selected["greedy_per"] < best["test_select"]["greedy_per"]:
                    best = record
                    atomic_save({"head": head.state_dict(), "step": step, "config": config,
                                 "phones": phones}, args.output / "best.pt")
        atomic_save({"head": head.state_dict(), "step": step, "config": config,
                     "phones": phones}, args.output / "last.pt")
        if best is None:
            raise RuntimeError("no evaluation was completed")
        head.load_state_dict(torch.load(args.output / "best.pt", weights_only=True)["head"])
        LOGGER.info("Selected step %d; evaluating test-report and validation once", best["step"])
        final = {
            "selected_step": best["step"],
            "steps_completed": step, "steps_planned": args.steps,
            "test_select": evaluate(head, test, selection, phones=phones),
            "test_report": evaluate(head, test, report, beam=True,
                                    hypotheses_path=args.output / "test-report-phone-hypotheses.jsonl", phones=phones),
            "validation_eligible_seen_by_encoder": evaluate(
                head, validation, eligible, beam=True,
                hypotheses_path=args.output / "validation-phone-hypotheses.jsonl", phones=phones),
            "history": history,
            "seconds": time.monotonic() - started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
    atomic_write_text(args.output / "metrics.json", json.dumps(final, indent=2) + "\n")
    if head.layer_logits is not None:
        LOGGER.info("learned layer weights: %s", [round(w, 3) for w in head.layer_logits.softmax(0).tolist()])
    for name in ("test_select", "test_report", "validation_eligible_seen_by_encoder"):
        result = final[name]
        LOGGER.info("%s: greedy PER %.2f%%%s", name, 100 * result["greedy_per"],
                    "" if "beam_per" not in result else
                    f", beam PER {100 * result['beam_per']:.2f}%, oracle PER@5 "
                    f"{100 * result['oracle_per_at_5']:.2f}%")


if __name__ == "__main__":
    main()
