"""Phone attention decoder on head C: joint CTC/attention phones from frozen Auto-AVSR features.

Head C's context transformer (initialised from its checkpoint) feeds both its CTC layer and a small
transformer decoder that writes the phone sequence left to right while attending to every frame.
Trained with ``ctc_weight`` CTC + the rest attention cross-entropy (teacher forcing). Checkpoints are
selected on test-select by greedy attention PER. At the end a joint CTC/attention beam search (CTC
prefix scores keep the decoder from inventing or dropping phones) writes 20-best
``phone-hypotheses.jsonl`` for both test halves, in the format the word-decoder pipeline reads.

``--init-autoavsr`` swaps the small decoder for Auto-AVSR's own 6x768 attention decoder (its self-attention,
cross-attention and feed-forward weights; new phone embedding and output layer), attending to the cached encoder
output it was trained on; head C is frozen and only supplies the CTC scores. ``--select-split`` selects
checkpoints on another cached split (held-out Seamless clips) instead of test-select.
"""
import argparse
import json
import logging
import math
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from VisualPhoneme.data import PHONEMES
from VisualPhoneme.evaluate_autoavsr_ctc import edit_counts
from VisualPhoneme.autoavsr_decoding import AutoAvsrDecoder, PositionalEncoding, load_autoavsr_joint
from VisualPhoneme.atomic_io import atomic_save, atomic_write_text
from VisualPhoneme.thermal import ThermalGuard
from VisualPhoneme.train_autoavsr_phone_head import (CLASSES, PhoneHead, Split, append_extra, build_head, greedy_phones,
                                                     time_mask)

LOGGER = logging.getLogger(__name__)
EOS = CLASSES  # start and end of a phone sequence; 0 (the CTC blank) pads decoder inputs


def positions(length: int, width: int, device) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    rate = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / width))
    table = torch.zeros(length, width, device=device)
    table[:, 0::2], table[:, 1::2] = torch.sin(position * rate), torch.cos(position * rate)
    return table


class PhoneAttention(nn.Module):
    def __init__(self, head: PhoneHead, layers: int = 4, dropout: float = 0.1, wide: AutoAvsrDecoder | None = None):
        super().__init__()
        self.head = head
        self.wide = wide
        if wide is not None:  # Auto-AVSR's decoder layers, phone-sized ends
            width = wide.after_norm.normalized_shape[0]
            wide.embed = nn.Sequential(nn.Embedding(CLASSES + 1, width, padding_idx=0), PositionalEncoding(width),
                                       nn.Dropout(dropout))
            wide.output_layer = nn.Linear(width, CLASSES + 1)
            head.requires_grad_(False)
            return
        width = head.project.out_features
        self.embed = nn.Embedding(CLASSES + 1, width, padding_idx=0)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            width, 8, 4 * width, dropout, batch_first=True, norm_first=True), layers)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, CLASSES + 1)

    def encode(self, features: torch.Tensor, lengths: torch.Tensor):
        """-> CTC log probs [batch, time*upsample, CLASSES], decoder memory, memory padding mask."""
        hidden = self.head.hidden(features, lengths)
        ctc = self.head.linear(hidden).reshape(features.shape[0], -1, self.head.classes).log_softmax(-1)
        padding = torch.arange(hidden.shape[1], device=hidden.device)[None] >= lengths.to(hidden.device)[:, None]
        if self.wide is not None:
            return ctc, features, padding  # the encoder output this decoder was trained to attend to
        return ctc, hidden + positions(hidden.shape[1], hidden.shape[2], hidden.device), padding

    def decode(self, tokens: torch.Tensor, memory: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        """Teacher-forced tokens [batch, steps] -> next-phone logits [batch, steps, CLASSES+1]."""
        if self.wide is not None:
            causal = torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool, device=tokens.device).tril()[None]
            x = self.wide.embed(tokens)
            for layer in self.wide.decoders:
                x = layer(x, causal, memory, ~padding[:, None, :])
            return self.wide.output_layer(self.wide.after_norm(x))
        x = self.embed(tokens) + positions(tokens.shape[1], memory.shape[2], tokens.device)
        causal = nn.Transformer.generate_square_subsequent_mask(tokens.shape[1], device=tokens.device)
        x = self.decoder(x, memory, tgt_mask=causal, tgt_is_causal=True, memory_key_padding_mask=padding)
        return self.output(self.norm(x))


def teacher_batch(sequences: list[list[int]], device):
    width = max(map(len, sequences)) + 1
    inputs = torch.tensor([[EOS] + s + [0] * (width - 1 - len(s)) for s in sequences], device=device)
    targets = torch.tensor([s + [EOS] + [-100] * (width - 1 - len(s)) for s in sequences], device=device)
    return inputs, targets


def next_log_probs(model: PhoneAttention, tokens, memory, padding) -> torch.Tensor:
    logits = model.decode(tokens, memory, padding)[:, -1].float()
    logits[:, 0] = -math.inf  # the blank is never a decoder output
    return logits.log_softmax(-1)


@torch.inference_mode()
def greedy_attention(model: PhoneAttention, memory, padding, max_length: int) -> list[list[int]]:
    tokens = torch.full((memory.shape[0], 1), EOS, device=memory.device)
    done = torch.zeros(memory.shape[0], dtype=torch.bool, device=memory.device)
    for _ in range(max_length):
        step = next_log_probs(model, tokens, memory, padding).argmax(-1).masked_fill(done, 0)
        tokens = torch.cat((tokens, step[:, None]), 1)
        done |= step == EOS
        if done.all():
            break
    return [[t for t in row[1:] if t != 0][:-1] if EOS in row[1:] else [t for t in row[1:] if t != 0]
            for row in tokens.tolist()]


def ctc_extend(x: np.ndarray, r_n: np.ndarray, r_b: np.ndarray, last: np.ndarray, candidates: np.ndarray):
    """CTC prefix log-probabilities of every prefix g+c (ESPnet's CTCPrefixScore, numpy).

    x: [T, classes] CTC log probs; r_n, r_b: [T, H] log P(x_1..t, prefix g, ending in a phone / blank);
    last: [H] last phone of g (-1 if empty); candidates: [H, K]. Returns psi [H, K] and r_n, r_b [T, H, K].
    """
    steps, (hyps, k) = len(x), candidates.shape
    y = x[:, candidates]  # [T, H, K]
    phi = np.where(candidates[None] == last[None, :, None], r_b[:, :, None], np.logaddexp(r_n, r_b)[:, :, None])
    new_n = np.full((steps, hyps, k), -np.inf)
    new_b = np.full((steps, hyps, k), -np.inf)
    new_n[0] = np.where((last < 0)[:, None], y[0], -np.inf)
    for t in range(1, steps):
        new_n[t] = np.logaddexp(new_n[t - 1], phi[t - 1]) + y[t]
        new_b[t] = np.logaddexp(new_n[t - 1], new_b[t - 1]) + x[t, 0]
    psi = np.logaddexp.reduce(np.concatenate((new_n[:1], phi[:-1] + y[1:])), axis=0)
    return psi, new_n, new_b


@torch.inference_mode()
def joint_beam(model: PhoneAttention, ctc: np.ndarray, memory, padding, beam: int = 20, top_n: int = 20,
               ctc_weight: float = 0.3, pre_beam: int = 10, max_length: int | None = None):
    """One clip: joint CTC/attention beam search -> [(phones, joint, attention, ctc)] best first."""
    steps = len(ctc)
    max_length = max_length or steps // 2
    live = [([], 0.0, 0.0, np.full(steps, -np.inf), np.cumsum(ctc[:, 0]))]  # tokens, att, ctc, r_n, r_b
    ended = []
    for _ in range(max_length):
        tokens = torch.tensor([[EOS] + h[0] for h in live], device=memory.device)
        att = next_log_probs(model, tokens, memory.expand(len(live), -1, -1),
                             padding.expand(len(live), -1)).double().cpu().numpy()
        for h, row in zip(live, att):
            final = float(np.logaddexp(h[3][-1], h[4][-1]))
            ended.append((h[0], (1 - ctc_weight) * (h[1] + row[EOS]) + ctc_weight * final, h[1] + row[EOS], final))
        candidates = np.argsort(-att[:, 1:EOS], axis=1)[:, :pre_beam] + 1
        last = np.array([h[0][-1] if h[0] else -1 for h in live])
        psi, new_n, new_b = ctc_extend(ctc, np.stack([h[3] for h in live], 1), np.stack([h[4] for h in live], 1),
                                       last, candidates)
        attention = np.array([h[1] for h in live])[:, None] + np.take_along_axis(att, candidates, 1)
        joint = (1 - ctc_weight) * attention + ctc_weight * psi
        best = np.argsort(-joint, axis=None)[:beam]
        live = [(live[i][0] + [int(candidates[i, j])], float(attention[i, j]), float(psi[i, j]),
                 new_n[:, i, j], new_b[:, i, j]) for i, j in zip(*np.unravel_index(best, joint.shape))]
        ended.sort(key=lambda e: -e[1])
        if len(ended) >= top_n and ended[top_n - 1][1] >= joint.flat[best[0]]:
            break  # both scores only fall as a prefix grows, so no live prefix can enter the top n
    else:
        ended += [(h[0], (1 - ctc_weight) * h[1] + ctc_weight * float(np.logaddexp(h[3][-1], h[4][-1])), h[1],
                   float(np.logaddexp(h[3][-1], h[4][-1]))) for h in live]
    return sorted(ended, key=lambda e: -e[1])[:top_n]


def per(rows, hypotheses) -> float:
    return sum(sum(edit_counts(r["phone_ids"], h)) for r, h in zip(rows, hypotheses)) / sum(
        len(r["phone_ids"]) for r in rows)


@torch.inference_mode()
def evaluate(model: PhoneAttention, split: Split, indices: list[int]) -> dict:
    model.eval()
    attention, ctc_greedy = [], []
    for start in range(0, len(indices), 64):
        chunk = indices[start:start + 64]
        features, lengths, _, _ = split.batch(chunk, model.head.upsample)
        ctc, memory, padding = model.encode(features, lengths // model.head.upsample)
        attention += greedy_attention(model, memory, padding, int(lengths.max()) // model.head.upsample)
        ctc_greedy += [greedy_phones(ctc[i, :int(lengths[i])].cpu()) for i in range(len(chunk))]
    model.train()
    rows = [split.rows[i] for i in indices]
    return {"clips": len(indices), "attention_greedy_per": per(rows, attention), "ctc_greedy_per": per(rows, ctc_greedy)}


@torch.inference_mode()
def export(model: PhoneAttention, split: Split, indices: list[int], output: Path, args) -> dict:
    model.eval()
    output.mkdir(parents=True, exist_ok=True)
    rows, results = [split.rows[i] for i in indices], []
    hypotheses_path = output / "phone-hypotheses.jsonl"
    temporary = hypotheses_path.with_name(hypotheses_path.name + ".tmp")
    with temporary.open("w") as handle:
        for index, row in zip(indices, rows):
            features, lengths, _, _ = split.batch([index], model.head.upsample)
            ctc, memory, padding = model.encode(features, lengths // model.head.upsample)
            found = joint_beam(model, ctc[0].double().cpu().numpy(), memory, padding, args.beam, args.top_n,
                               args.decode_ctc_weight, args.pre_beam)
            results.append([f[0] for f in found])
            handle.write(json.dumps({
                "clip_id": row["clip_id"], "reference_phones": [PHONEMES[i - 1] for i in row["phone_ids"]],
                "reference_words": row["transcript"].split(),
                "phone_hypotheses": [{"rank": rank, "phones": [PHONEMES[i - 1] for i in phones],
                                      "ctc_log_score": c, "attention_log_score": a, "joint_score": j}
                                     for rank, (phones, j, a, c) in enumerate(found, 1)]}) + "\n")
    temporary.replace(hypotheses_path)
    errors = [[sum(edit_counts(r["phone_ids"], h)) for h in hyps] for r, hyps in zip(rows, results)]
    phones = sum(len(r["phone_ids"]) for r in rows)
    metrics = {"clips": len(rows), "beam_per": sum(e[0] for e in errors) / phones,
               **{f"oracle_per_at_{n}": sum(min(e[:n]) for e in errors) / phones for n in (5, 20)}}
    atomic_write_text(output / "metrics.json", json.dumps(metrics, indent=2) + "\n")
    model.train()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102"))
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-masked-20261106/best.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decoder-layers", type=int, default=4)
    parser.add_argument("--ctc-weight", type=float, default=0.3, help="training loss weight on CTC")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--max-minutes", type=float, default=75)
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--pre-beam", type=int, default=10, help="attention-ranked phones CTC-scored per prefix")
    parser.add_argument("--decode-ctc-weight", type=float, default=0.3)
    parser.add_argument("--extra-train", type=Path, nargs="*", default=[],
                        help="extra cached-feature splits mixed uniformly into training (e.g. LRS3 pretrain)")
    parser.add_argument("--resume", type=Path, help="start from this best.pt (fresh optimizer and schedule)")
    parser.add_argument("--patience", type=int, default=0, help="stop after N evaluations without improvement (0: off)")
    parser.add_argument("--init-autoavsr", type=Path, help="Auto-AVSR model.pth: warm-start from its decoder")
    parser.add_argument("--reused-rate", type=float, default=0.1, help="learning-rate factor of the transferred layers")
    parser.add_argument("--select-split", nargs=2, metavar=("DIR", "ROWS"),
                        help="select checkpoints on cached split DIR rows ROWS (python slice), not test-select")
    parser.add_argument("--export-only", action="store_true", help="skip training; export from OUTPUT/best.pt")
    parser.add_argument("--export-split", nargs=3, metavar=("NAME", "DIR", "ROWS"),
                        help="export cached split DIR rows ROWS (python slice) to OUTPUT/NAME instead of the test halves")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.output / "train.log"), logging.StreamHandler()], force=True)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    test = Split(args.features / "test", device)
    half = len(test.rows) // 2  # "selection" below is test-select unless --select-split
    selection, report = list(range(half)), list(range(half, len(test.rows)))
    head_checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    head_config = head_checkpoint["config"]
    head = build_head(head_config, test.features.shape[-1])
    head.load_state_dict(head_checkpoint["head"])
    wide = load_autoavsr_joint(args.init_autoavsr)[1] if args.init_autoavsr else None
    model = PhoneAttention(head, args.decoder_layers, head_config["dropout"], wide).to(device)
    chosen = test
    if args.select_split:
        chosen = Split(Path(args.select_split[0]), device)
        selection = list(range(len(chosen.rows)))[slice(*(int(p) if p else None for p in args.select_split[1].split(":")))]
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True)["model"])
    config = {**{k: str(v) if isinstance(v, Path) else [str(p) for p in v] if k == "extra_train" else v
                 for k, v in vars(args).items()}, "head_config": head_config}
    LOGGER.info("Config: %s", config)

    if not args.export_only:
        atomic_write_text(args.output / "config.json", json.dumps(config, indent=2) + "\n")
        train = Split(args.features / "train", device)
        LOGGER.info("extra training clips: %d", len(append_extra(train, args.extra_train, 0)[0]))
        reused = [p for p in (wide.decoders.parameters() if wide else [])]  # transferred layers
        fresh = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in reused)]
        optimizer = torch.optim.AdamW([{"params": fresh}, {"params": reused, "lr": args.learning_rate * args.reused_rate}],
                                      lr=args.learning_rate, weight_decay=args.weight_decay)
        warmup = max(1, args.steps // 20)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
            (step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(step, args.steps) / args.steps))))
        ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
        history, best, started = [], None, time.monotonic()
        with ThermalGuard(args.output, True):
            if args.resume:
                # The resumed model is the baseline: best.pt is replaced only by a better step.
                best = {"step": 0, "selection": evaluate(model, chosen, selection), "seconds": 0.0}
                history.append(best)
                LOGGER.info("resumed model: selection attention greedy PER %.2f%%, CTC greedy PER %.2f%%",
                            100 * best["selection"]["attention_greedy_per"],
                            100 * best["selection"]["ctc_greedy_per"])
            for step in range(1, args.steps + 1):
                if stopping or (args.output / "PAUSE").exists() or time.monotonic() - started > args.max_minutes * 60:
                    LOGGER.warning("Stopped at step %d before the planned %d; run is incomplete", step - 1, args.steps)
                    break
                indices = generator.choice(len(train.rows), args.batch_size, replace=False).tolist()
                features, lengths, targets, target_lengths = train.batch(indices, head.upsample)
                frames = lengths // head.upsample
                features = time_mask(features, frames, head_config["time_masks"], head_config["time_mask_width"],
                                     generator)
                ctc, memory, padding = model.encode(features, frames)
                inputs, labels = teacher_batch([train.rows[i]["phone_ids"] for i in indices], device)
                logits = model.decode(inputs, memory, padding)
                attention = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100,
                                            label_smoothing=args.label_smoothing)
                loss = attention if wide else (  # the frozen head's CTC has nothing to learn
                    args.ctc_weight * ctc_loss(ctc.transpose(0, 1), targets, lengths, target_lengths)
                    + (1 - args.ctc_weight) * attention)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                scheduler.step()
                if step % args.eval_every == 0 or step == args.steps:
                    selected = evaluate(model, chosen, selection)
                    record = {"step": step, "loss": loss.item(), "attention_loss": attention.item(),
                              "selection": selected, "seconds": time.monotonic() - started}
                    history.append(record)
                    LOGGER.info("step %d loss %.3f selection attention greedy PER %.2f%%, CTC greedy PER %.2f%%",
                                step, loss.item(), 100 * selected["attention_greedy_per"],
                                100 * selected["ctc_greedy_per"])
                    if best is None or selected["attention_greedy_per"] < best["selection"]["attention_greedy_per"]:
                        best = record
                        atomic_save({"model": model.state_dict(), "step": step, "config": config},
                                    args.output / "best.pt")
                    elif args.patience and step - best["step"] >= args.patience * args.eval_every:
                        LOGGER.info("No improvement for %d evaluations; stopping at step %d", args.patience, step)
                        break
        if best is None:
            raise RuntimeError("no evaluation was completed")
        atomic_write_text(args.output / "history.json", json.dumps(history, indent=2) + "\n")
        LOGGER.info("Selected step %d", best["step"])
        if best["step"] == 0:
            # No step beat the resumed model; export it rather than a stale OUTPUT/best.pt.
            resumed = torch.load(args.resume, map_location="cpu", weights_only=True)["model"]
            atomic_save({"model": resumed, "step": 0, "config": config}, args.output / "best.pt")

    model.load_state_dict(torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)["model"])
    exports = (("select", test, selection), ("report", test, report))
    if args.export_split:
        name, directory, rows = args.export_split
        split = Split(Path(directory), device)
        start, stop = (int(part) if part else None for part in rows.split(":"))
        exports = ((name, split, list(range(len(split.rows)))[start:stop]),)
    with ThermalGuard(args.output, True):
        for name, split, indices in exports:
            started = time.monotonic()
            metrics = export(model, split, indices, args.output / name, args)
            LOGGER.info("test-%s joint beam: %s (%.0f s)", name,
                        {k: round(100 * v, 2) if isinstance(v, float) else v for k, v in metrics.items()},
                        time.monotonic() - started)


if __name__ == "__main__":
    main()
