"""Qwen3.5-9B listwise chooser: read the phone evidence and the reranker's top 10 sentences, name the best one.

The learned reranker (seamless_reranker.py, 29.33%) combines per-sentence scores and is near its limit while the
pool oracle is ~18%. Here the 9B sees the head's top 3 phone paths and the top 10 candidates side by side (lettered
A-J in reranker order) and is trained with a fresh LoRA to put probability on the letter(s) with the fewest word
errors (loss -log sum of their probabilities over the ten letters). Training data are the Seamless lists, whose
order comes from out-of-fold reranker scores; 400 Seamless clips are held out to fit one weight for combining
with the reranker score. Test (all 1,321 clips) is scored once: the chooser alone and combined, each against the
reranker's own choice (candidate A).

``--generate`` trains the same prompt to write the transcript instead (target: the reference); each candidate's
score is then minus its word edit distance to the generated sentence (averaged over candidate orders), and the
free generation is reported too. ``--combine`` (CPU only) mixes saved scores of several runs: each argument is a
comma-separated group of run directories whose scores are averaged (e.g. seeds), and one weight per group is
fitted on the held-out clips. A killed training run resumes from its last 2,000-example save.
``--rich`` adds each candidate's own evidence to its line: its dictionary phones (to compare with the phone
hypotheses directly) and how many of the six candidate sources produced it.
"""
import argparse
import functools
import itertools
import json
import logging
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from CompetitiveWordDecoder import pooled_rescoring as pooled
from CompetitiveWordDecoder.train_vallr_clean import LORA_TARGETS, edit_distance
from PhonemeDecoder.evaluate_qwen_direct import words
from VisualPhoneme.prepare_lrs3 import transcript_phones
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)
LETTERS = "ABCDEFGHIJ"
HYPOTHESES = Path("checkpoints/posterior-headC-pretrainall-20261207/phones20")
RICH = False  # --rich
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1e6)  # 1e6 = chooser alone


def phone_evidence(directories: list[Path]) -> dict[str, list[str]]:
    """clip_id -> top 3 phone paths of each directory in turn (reference fields in the files are never read)."""
    evidence = {}
    for directory in directories:
        for path in sorted(directory.glob("*/phone-hypotheses.jsonl")):
            for r in map(json.loads, path.open()):
                evidence.setdefault(r["clip_id"], []).extend(" ".join(h["phones"]) for h in r["phone_hypotheses"][:3])
    return evidence


@functools.cache
def spoken(text: str) -> str:
    return " ".join(transcript_phones(text)[0])


def line(c: dict) -> str:
    return f"{c['text']} | {spoken(c['text'])} | {c['sources']} of 6 sources" if RICH else c["text"]


def prompt(paths: list[str], candidates: list[dict], ending: str = "Most accurate candidate:") -> str:
    return ("Lip-reading phone hypotheses (ARPAbet, best first):\n"
            + "".join(f"{i + 1}. {p}\n" for i, p in enumerate(paths))
            + "Candidate transcripts:\n"
            + "".join(f"{LETTERS[i]}. {line(c)}\n" for i, c in enumerate(candidates))
            + ending)


def letter_log_probs(model, tokenizer, letters: torch.Tensor, rows: list[dict], evidence: dict) -> torch.Tensor:
    """[len(candidates)] log softmax over the candidates' letters at the answer position, for one clip."""
    (row,) = rows
    ids = tokenizer(prompt(evidence[row["clip_id"]], row["candidates"]), return_tensors="pt").input_ids.cuda()
    logits = model(input_ids=ids).logits[0, -1].float()
    return logits[letters[:len(row["candidates"])]].log_softmax(-1)


def generation_loss(model, tokenizer, row: dict, evidence: dict) -> torch.Tensor:
    """LM loss of the reference transcript (+ end of sequence) after the prompt."""
    start = tokenizer(prompt(evidence[row["clip_id"]], row["candidates"], "Transcript:")).input_ids
    target = tokenizer(" " + row["reference"], add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
    logits = model(input_ids=torch.tensor([start + target]).cuda()).logits[0, len(start) - 1:-1].float()
    return torch.nn.functional.cross_entropy(logits, torch.tensor(target).cuda())


def generate(model, tokenizer, row: dict, evidence: dict) -> list[str]:
    ids = tokenizer(prompt(evidence[row["clip_id"]], row["candidates"], "Transcript:"),
                    return_tensors="pt").input_ids.cuda()
    out = model.generate(input_ids=ids, max_new_tokens=64, do_sample=False, use_cache=True,
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    return words(tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("\n")[0])


def distance_scores(candidates: list[dict], generations: list[list[str]]) -> list[float]:
    """Per candidate: minus its mean word edit distance to the generated sentences."""
    return [-sum(edit_distance(c["text"].split(), g) for g in generations) / len(generations) for c in candidates]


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
def score(model, tokenizer, letters, rows: list[dict], evidence: dict, permutations: int,
          generative: bool = False) -> tuple[list[list[float]], list[str]]:
    """Per-candidate scores, and with ``generative`` the sentence written for the lists' own order.

    permutations 1: the lists' own order; more: that order plus random ones, averaged (position debiasing)."""
    model.eval()
    rng = random.Random(1)
    result, texts = [], []
    for row in rows:
        n = len(row["candidates"])
        orders = [list(range(n))] + [rng.sample(range(n), n) for _ in range(permutations - 1)]
        if generative:
            generations = [generate(model, tokenizer, permuted(row, order), evidence) for order in orders]
            result.append(distance_scores(row["candidates"], generations))
            texts.append(" ".join(generations[0]))
        else:
            result.append(averaged(model, tokenizer, letters, row, evidence, orders))
    return result, texts


def combine(args, holdout: list[dict], test: list[dict]) -> None:
    """Fit one weight per group of saved run scores on the held-out clips; report test once."""
    groups = []
    listed = {r["clip_id"]: {c["text"] for c in r["candidates"]} for r in test}
    for directory in ",".join(args.combine).split(","):  # scores are keyed by clip only: refuse other lists
        for r in map(json.loads, (Path(directory) / "test-chooser.jsonl").open()):
            assert r["text"] in listed.get(r["clip_id"], {r["text"]}), f"{directory} was not scored on {args.lists}"
    for group in args.combine:
        tables = [{(r["split"], r["clip_id"]): r["scores"] for r in map(json.loads, (Path(d) / "scores.jsonl").open())}
                  for d in group.split(",")]
        groups.append(lambda split, clip, tables=tables: np.mean([t[split, clip] for t in tables], axis=0))
    grid = np.array(list(itertools.product(WEIGHTS[:-1], repeat=len(groups))))

    def chosen(split: str, rows: list[dict]) -> np.ndarray:  # [clips, grid points] -> candidate index
        out = []
        for r in rows:
            base = np.array([c["score"] for c in r["candidates"]])
            features = np.stack([g(split, r["clip_id"]) for g in groups])
            out.append(np.argmax(base[None] + grid @ features, axis=1))  # first max: reranker order on ties
        return np.array(out)

    errors = lambda rows, idx: sum(r["candidates"][i]["errors"] for r, i in zip(rows, idx))
    held = chosen("holdout", holdout)
    totals = [errors(holdout, held[:, k]) for k in range(len(grid))]
    best = int(np.argmin(totals))
    picked = chosen("test", test)[:, best].tolist()
    result = {"groups": args.combine, "weights": grid[best].tolist(),
              "holdout_wer": totals[best] / sum(len(r["reference"].split()) for r in holdout),
              "test_reranker": wer(test, [0] * len(test)), "test_combined": wer(test, picked),
              "combined_vs_reranker": compare(test, picked, [0] * len(test))}
    LOGGER.info("combine %s: weights %s, holdout %.2f%%, test %.2f%% vs reranker %.2f%% %s", args.combine,
                result["weights"], 100 * result["holdout_wer"], 100 * result["test_combined"],
                100 * result["test_reranker"], result["combined_vs_reranker"])
    if args.baseline:
        old = {(r := json.loads(line))["clip_id"]: r["text"].split() for line in args.baseline.open()}
        clips = [{"reference": r["reference"].split()} for r in test]
        result["vs_baseline"] = pooled.compare(clips, [r["candidates"][i]["text"].split() for r, i in zip(test, picked)],
                                               [old[r["clip_id"]] for r in test])
        LOGGER.info("vs %s: %s", args.baseline, result["vs_baseline"])
    with (args.output / "test-chooser.jsonl").open("w") as handle:
        for row, i in zip(test, picked):
            handle.write(json.dumps({"clip_id": row["clip_id"], "reference": row["reference"],
                                     "text": row["candidates"][i]["text"]}) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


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
    assert distance_scores(row["candidates"], [["a", "c"], ["a"]]) == [-1.0, -0.5, -0.5]
    assert spoken("go home") == "G OW HH OW M"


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
    parser.add_argument("--generate", action="store_true", help="train to write the transcript; see module doc")
    parser.add_argument("--rich", action="store_true", help="per-candidate phones and source count; see module doc")
    parser.add_argument("--evidence", type=Path, nargs="+", default=[HYPOTHESES], help="phones20-style directories "
                        "(SET/phone-hypotheses.jsonl); the prompt lists the top 3 phone paths of each, in this order")
    parser.add_argument("--seed", type=int, default=0, help="LoRA init, training order and training shuffles")
    parser.add_argument("--combine", nargs="+", metavar="DIR[,DIR]", help="CPU only; see module doc")
    parser.add_argument("--baseline", type=Path, help="--combine: earlier test-chooser.jsonl to compare with")
    parser.add_argument("--max-minutes", type=float, default=300.0, help="training time cap; evaluation follows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    global RICH
    RICH = args.rich
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "chooser.log"), logging.StreamHandler()])
    rows = [json.loads(line) for line in args.lists.open()]
    evidence = phone_evidence(args.evidence)
    test = [r for r in rows if r["split"] == "test"][:args.limit]
    seamless = [r for r in rows if r["split"] != "test"]
    random.Random(0).shuffle(seamless)
    holdout, train = seamless[:args.holdout], seamless[args.holdout:][:args.limit]
    if args.shuffle and not args.generate:
        train = [r for r in train if len({c["errors"] for c in r["candidates"]}) > 1]
    if args.seed:
        random.Random(args.seed).shuffle(train)
    if args.combine:
        combine(args, holdout, test)
        return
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
            old = args.output / "metrics.json"  # keep the record of a time-capped run
            trained = {k: v for k, v in json.loads(old.read_text()).items()
                       if k.startswith("examples_")} if old.exists() else {}
        else:
            partial, first = args.output / "adapter-partial", 0
            torch.manual_seed(args.seed)
            assert 2000 % args.accumulation == 0, "saves every 2,000 examples must fall on an optimiser step"
            if (args.output / "adapter-saving" / "examples").exists() and not partial.exists():
                (args.output / "adapter-saving").rename(partial)  # killed between the two renames of a save
            if (partial / "examples").exists():  # killed mid-training: continue (fresh optimiser state)
                model = PeftModel.from_pretrained(model, partial, is_trainable=True).cuda()
                first = int((partial / "examples").read_text())
                LOGGER.info("resuming after %d examples", first)
            else:
                model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                                                         lora_dropout=0.05, bias="none",
                                                         target_modules=LORA_TARGETS))
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
            optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
            steps = int(len(train) * args.epochs)
            schedule = torch.optim.lr_scheduler.LambdaLR(  # 5% warmup, then linear decay
                optimiser, lambda s: min(1.0, (s + first // args.accumulation + 1)
                                         / max(1, steps // (20 * args.accumulation)))
                * max(0.0, 1 - (s * args.accumulation + first) / steps))
            started, running = time.monotonic(), []
            model.train()
            step = first - 1
            for step in range(first, steps):
                row = train[step % len(train)]
                if args.shuffle:
                    row = permuted(row, random.Random(args.seed * 1_000_003 + step).sample(
                        range(len(row["candidates"])), len(row["candidates"])))
                loss = (generation_loss(model, tokenizer, row, evidence) if args.generate else
                        target_loss(letter_log_probs(model, tokenizer, letters, [row], evidence), row))
                (loss / args.accumulation).backward()
                running.append(float(loss))
                if (step + 1) % args.accumulation == 0 or step + 1 == steps:  # the tail too
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimiser.step()
                    schedule.step()
                    optimiser.zero_grad()
                if (step + 1) % 400 == 0:
                    LOGGER.info("example %d/%d loss %.4f (%.0f min)", step + 1, steps, sum(running) / len(running),
                                (time.monotonic() - started) / 60)
                    running = []
                if (step + 1) % 2000 == 0:  # a reboot or freeze then costs at most 2,000 examples of work
                    saving = args.output / "adapter-saving"  # written aside, so a kill mid-save keeps the old one
                    model.save_pretrained(saving)
                    (saving / "examples").write_text(str(step + 1))
                    shutil.rmtree(partial, ignore_errors=True)
                    saving.rename(partial)
                if time.monotonic() - started > 60 * args.max_minutes:
                    LOGGER.warning("time cap after %d/%d examples", step + 1, steps)
                    break
            model.save_pretrained(args.output / "adapter")
            trained = {"examples_trained": step + 1, "examples_planned": steps}
        (held, held_text), (tested, tested_text) = (
            score(model, tokenizer, letters, part, evidence, args.permutations, args.generate)
            for part in (holdout, test))
    with (args.output / "scores.jsonl").open("w") as handle:  # read by --combine
        for split, part, values in (("holdout", holdout, held), ("test", test, tested)):
            for row, value in zip(part, values):
                handle.write(json.dumps({"split": split, "clip_id": row["clip_id"], "scores": value}) + "\n")
    if args.generate:
        free = lambda part, texts: sum(edit_distance(r["reference"].split(), t.split()) for r, t in zip(part, texts)) \
            / sum(len(r["reference"].split()) for r in part)
        trained |= {"holdout_free_generation": free(holdout, held_text), "test_free_generation": free(test, tested_text)}
        LOGGER.info("free generation: holdout %.2f%%, test %.2f%%", 100 * trained["holdout_free_generation"],
                    100 * trained["test_free_generation"])
        (args.output / "test-generated.jsonl").write_text("".join(
            json.dumps({"clip_id": r["clip_id"], "reference": r["reference"], "text": t}) + "\n"
            for r, t in zip(test, tested_text)))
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
