"""Qwen3.5-9B listwise chooser: read the phone evidence and the reranker's top 10 sentences, name the best one.

The learned reranker (seamless_reranker.py, 29.33%) combines per-sentence scores and is near its limit while the
pool oracle is ~18%. Here the 9B sees the head's top 3 phone paths and the top 10 candidates side by side (lettered
A-J in reranker order) and is trained with a fresh LoRA to put probability on the letter(s) with the fewest word
errors (loss -log sum of their probabilities over the ten letters). Training data are the Seamless lists, whose
order comes from out-of-fold reranker scores; 400 Seamless clips are held out to fit one weight for combining
with the reranker score. Test (all 1,321 clips) is scored once: the chooser alone and combined, each against the
reranker's own choice (candidate A).
"""
import argparse
import json
import logging
import math
from pathlib import Path
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from CompetitiveWordDecoder import pooled_rescoring as pooled
from CompetitiveWordDecoder.train_vallr_clean import LORA_TARGETS
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)
LETTERS = "ABCDEFGHIJ"
HYPOTHESES = Path("checkpoints/posterior-headC-pretrainall-20261207/phones20")
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1e6)  # 1e6 = chooser alone


def phone_evidence(directory: Path) -> dict[str, list[str]]:
    """clip_id -> top 3 phone paths (reference fields in the file are never read)."""
    return {(r := json.loads(line))["clip_id"]: [" ".join(h["phones"]) for h in r["phone_hypotheses"][:3]]
            for path in directory.glob("*/phone-hypotheses.jsonl") for line in path.open()}


def prompt(paths: list[str], candidates: list[dict]) -> str:
    return ("Lip-reading phone hypotheses (ARPAbet, best first):\n"
            + "".join(f"{i + 1}. {p}\n" for i, p in enumerate(paths))
            + "Candidate transcripts:\n"
            + "".join(f"{LETTERS[i]}. {c['text']}\n" for i, c in enumerate(candidates))
            + "Most accurate candidate:")


def letter_log_probs(model, tokenizer, letters: torch.Tensor, rows: list[dict], evidence: dict) -> torch.Tensor:
    """[len(candidates)] log softmax over the candidates' letters at the answer position, for one clip."""
    (row,) = rows
    ids = tokenizer(prompt(evidence[row["clip_id"]], row["candidates"]), return_tensors="pt").input_ids.cuda()
    logits = model(input_ids=ids).logits[0, -1].float()
    return logits[letters[:len(row["candidates"])]].log_softmax(-1)


def permuted(row: dict, order: list[int]) -> dict:
    return row | {"candidates": [row["candidates"][i] for i in order]}


def averaged(model, tokenizer, letters, row: dict, evidence: dict, orders: list[list[int]]) -> list[float]:
    """Mean over candidate orders of each candidate's letter log prob, back in the row's own order."""
    total = [0.0] * len(row["candidates"])
    for order in orders:
        lp = letter_log_probs(model, tokenizer, letters, [permuted(row, order)], evidence).tolist()
        for slot, i in enumerate(order):
            total[i] += lp[slot] / len(orders)
    return total


def target_loss(log_probs: torch.Tensor, row: dict) -> torch.Tensor:
    errors = [c["errors"] for c in row["candidates"]]
    best = [i for i, e in enumerate(errors) if e == min(errors)]
    return -torch.logsumexp(log_probs[best], 0)


@torch.no_grad()
def score(model, tokenizer, letters, rows: list[dict], evidence: dict, permutations: int) -> list[list[float]]:
    """permutations 1: the lists' own order; more: that order plus random ones, averaged (position debiasing)."""
    model.eval()
    rng = random.Random(1)
    result = []
    for row in rows:
        n = len(row["candidates"])
        orders = [list(range(n))] + [rng.sample(range(n), n) for _ in range(permutations - 1)]
        result.append(averaged(model, tokenizer, letters, row, evidence, orders))
    return result


def picks(rows: list[dict], chooser: list[list[float]], weight: float) -> list[int]:
    """Index maximising reranker score + weight * chooser log prob (ties: reranker order)."""
    return [max(range(len(r["candidates"])), key=lambda i: (r["candidates"][i]["score"] + weight * lp[i], -i))
            for r, lp in zip(rows, chooser)]


def wer(rows: list[dict], chosen: list[int]) -> float:
    return sum(r["candidates"][i]["errors"] for r, i in zip(rows, chosen)) / sum(
        len(r["reference"].split()) for r in rows)


def compare(rows: list[dict], new: list[int], old: list[int]) -> dict:
    clips = [{"reference": r["reference"].split(), "texts": [c["text"].split() for c in r["candidates"]]} for r in rows]
    return pooled.compare(clips, [c["texts"][i] for c, i in zip(clips, new)], [c["texts"][i] for c, i in zip(clips, old)])


def self_check() -> None:
    row = {"reference": "a b", "candidates": [{"text": "a b", "score": 0.0, "errors": 0},
                                               {"text": "a", "score": -1.0, "errors": 1},
                                               {"text": "a c", "score": -2.0, "errors": 1}]}
    assert picks([row], [[-5.0, -0.1, -5.0]], 0.0) == [0]  # weight 0: the reranker's choice
    assert picks([row], [[-5.0, -0.1, -5.0]], 1e6) == [1]  # chooser alone
    assert wer([row], [1]) == 0.5
    good, bad = torch.tensor([-0.1, -3.0, -3.0]), torch.tensor([-3.0, -0.1, -3.0])
    assert target_loss(good, row) < target_loss(bad, row)
    assert permuted(row, [2, 0, 1])["candidates"][0]["text"] == "a c"


def main() -> None:
    self_check()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lists", type=Path, default=Path("checkpoints/seamless-reranker-lists-20261215/lists.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--holdout", type=int, default=400)
    parser.add_argument("--limit", type=int, help="smoke test: first N training clips and N test clips")
    parser.add_argument("--shuffle", action="store_true", help="train on randomly ordered candidates and skip "
                        "lists whose candidates all tie (no signal)")
    parser.add_argument("--permutations", type=int, default=1, help="test-time candidate orders to average")
    parser.add_argument("--max-minutes", type=float, default=300.0, help="training time cap; evaluation follows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "chooser.log"), logging.StreamHandler()])
    rows = [json.loads(line) for line in args.lists.open()]
    evidence = phone_evidence(HYPOTHESES)
    test = [r for r in rows if r["split"] == "test"][:args.limit]
    seamless = [r for r in rows if r["split"] != "test"]
    random.Random(0).shuffle(seamless)
    holdout, train = seamless[:args.holdout], seamless[args.holdout:][:args.limit]
    if args.shuffle:
        train = [r for r in train if len({c["errors"] for c in r["candidates"]}) > 1]
    LOGGER.info("train %d, holdout %d, test %d; test oracle@10 %.2f%%, reranker %.2f%%", len(train), len(holdout),
                len(test), 100 * wer(test, [min(range(len(r["candidates"])), key=lambda i: r["candidates"][i]["errors"])
                                            for r in test]), 100 * wer(test, [0] * len(test)))

    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=".cache/huggingface/hub", local_files_only=True)
    letters = torch.tensor([tokenizer(" " + c, add_special_tokens=False).input_ids[0] for c in LETTERS]).cuda()
    assert all(len(tokenizer(" " + c, add_special_tokens=False).input_ids) == 1 for c in LETTERS)
    model = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=".cache/huggingface/hub", local_files_only=True,
                                                 dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    with ThermalGuard(args.output, True):
        if (args.output / "adapter").exists():
            model = PeftModel.from_pretrained(model, args.output / "adapter").cuda()
            LOGGER.info("loaded trained adapter; evaluating only")
            trained = {}
        else:
            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
                                                     bias="none", target_modules=LORA_TARGETS))
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
            optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
            steps = int(len(train) * args.epochs)
            schedule = torch.optim.lr_scheduler.LambdaLR(  # 5% warmup, then linear decay
                optimiser, lambda s: min(1.0, (s + 1) / max(1, steps // (20 * args.accumulation)))
                * max(0.0, 1 - s * args.accumulation / steps))
            started, running = time.monotonic(), []
            model.train()
            for step in range(steps):
                row = train[step % len(train)]
                if args.shuffle:
                    row = permuted(row, random.Random(step).sample(range(len(row["candidates"])),
                                                                   len(row["candidates"])))
                loss = target_loss(letter_log_probs(model, tokenizer, letters, [row], evidence), row)
                (loss / args.accumulation).backward()
                running.append(float(loss))
                if (step + 1) % args.accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimiser.step()
                    schedule.step()
                    optimiser.zero_grad()
                if (step + 1) % 400 == 0:
                    LOGGER.info("example %d/%d loss %.4f (%.0f min)", step + 1, steps, sum(running) / len(running),
                                (time.monotonic() - started) / 60)
                    running = []
                if (step + 1) % 2000 == 0:  # a reboot or freeze then costs at most 2,000 examples of work
                    model.save_pretrained(args.output / "adapter-partial")
                    (args.output / "adapter-partial" / "examples").write_text(str(step + 1))
                if time.monotonic() - started > 60 * args.max_minutes:
                    LOGGER.warning("time cap after %d/%d examples", step + 1, steps)
                    break
            model.save_pretrained(args.output / "adapter")
            trained = {"examples_trained": step + 1, "examples_planned": steps}
        held, tested = (score(model, tokenizer, letters, part, evidence, args.permutations) for part in (holdout, test))
    fits = {w: wer(holdout, picks(holdout, held, w)) for w in WEIGHTS}
    weight = min(WEIGHTS, key=lambda w: (fits[w], w))
    reranker = [0] * len(test)
    alone, combined = picks(test, tested, 1e6), picks(test, tested, weight)
    result = trained | {"holdout_wer_by_weight": {str(w): v for w, v in fits.items()}, "weight": weight,
              "test_reranker": wer(test, reranker), "test_chooser": wer(test, alone),
              "test_combined": wer(test, combined),
              "test_oracle10": wer(test, [min(range(len(r["candidates"])), key=lambda i: r["candidates"][i]["errors"])
                                          for r in test]),
              "chooser_vs_reranker": compare(test, alone, reranker),
              "combined_vs_reranker": compare(test, combined, reranker)}
    LOGGER.info("holdout: reranker %.2f%%, chooser %.2f%%, best weight %g %.2f%%", 100 * fits[0.0], 100 * fits[1e6],
                weight, 100 * fits[weight])
    LOGGER.info("test: reranker %.2f%%, chooser %.2f%% %s, combined %.2f%% %s (oracle@10 %.2f%%)",
                100 * result["test_reranker"], 100 * result["test_chooser"], result["chooser_vs_reranker"],
                100 * result["test_combined"], result["combined_vs_reranker"], 100 * result["test_oracle10"])
    with (args.output / "test-chooser.jsonl").open("w") as handle:
        for row, lp, i in zip(test, tested, combined):
            handle.write(json.dumps({"clip_id": row["clip_id"], "reference": row["reference"],
                                     "text": row["candidates"][i]["text"], "letter_log_probs": lp}) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
