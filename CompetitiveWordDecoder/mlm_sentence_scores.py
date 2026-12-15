"""Masked-LM pseudo-log-likelihood (PLL) of candidate sentences: a score that reads context on both sides.

Each token is masked in turn and scored given every other token (Salazar et al. 2020); the PLL is the sum. Input
sentences are the ``text`` fields of lm_sentence_scores.py outputs (every distinct candidate sentence), so no
reference is read. Writes ``{"text", "pll", "tokens", "scorer"}`` rows.
"""
import argparse
import json
import logging
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)


@torch.inference_mode()
def pseudo_log_likelihoods(model, tokenizer, sentences: list[str], batch_tokens: int) -> list[tuple[float, int]]:
    """Per sentence: (sum over tokens of log P(token | all other tokens), token count)."""
    encoded = [tokenizer(" " + s if s else s)["input_ids"] for s in sentences]  # leading space: mid-text BPE forms
    jobs = [(n, i) for n, ids in enumerate(encoded) for i in range(1, len(ids) - 1)]  # skip <s> and </s>
    jobs.sort(key=lambda job: len(encoded[job[0]]))
    totals = [0.0] * len(sentences)
    start = 0
    while start < len(jobs):
        stop = start
        while stop < len(jobs) and (stop - start + 1) * len(encoded[jobs[stop][0]]) <= batch_tokens:
            stop += 1
        stop = max(stop, start + 1)
        chunk = jobs[start:stop]
        width = max(len(encoded[n]) for n, _ in chunk)
        batch = torch.full((len(chunk), width), tokenizer.pad_token_id)
        for row, (n, i) in enumerate(chunk):
            batch[row, :len(encoded[n])] = torch.tensor(encoded[n])
        positions = torch.tensor([i for _, i in chunk])
        rows = torch.arange(len(chunk))
        truth = batch[rows, positions].clone()
        batch[rows, positions] = tokenizer.mask_token_id
        batch = batch.to(model.device)
        logits = model(input_ids=batch, attention_mask=(batch != tokenizer.pad_token_id).long()).logits
        picked = logits[rows.to(model.device), positions.to(model.device)].float().log_softmax(-1)
        values = picked.gather(-1, truth.to(model.device)[:, None])[:, 0].tolist()
        for (n, _), value in zip(chunk, values):
            totals[n] += value
        start = stop
    return [(total, len(ids) - 2) for total, ids in zip(totals, encoded)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentences", type=Path, nargs="+", required=True, help="lm_sentence_scores.py outputs")
    parser.add_argument("--model", default="FacebookAI/roberta-large")
    parser.add_argument("--batch-tokens", type=int, default=65536)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True)
    sentences = sorted({json.loads(line)["text"] for path in args.sentences for line in path.open() if line.strip()})
    LOGGER.info("%d distinct sentences", len(sentences))
    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=".cache/huggingface/hub")
    model = AutoModelForMaskedLM.from_pretrained(args.model, cache_dir=".cache/huggingface/hub",
                                                 dtype=torch.bfloat16).cuda().eval()
    self_check(model, tokenizer)
    partial = args.output.with_name(args.output.name + ".partial")
    if partial.exists():  # resume after a thermal kill: keep whole rows, score the rest
        text = partial.read_text()
        partial.write_text(text[:text.rfind("\n") + 1])
        done = {json.loads(line)["text"] for line in partial.open()}
        sentences = [s for s in sentences if s not in done]
        LOGGER.info("resuming: %d already scored, %d left", len(done), len(sentences))
    with ThermalGuard(args.output.parent, True), partial.open("a") as handle:
        for start in range(0, len(sentences), 50000):
            part = sentences[start:start + 50000]
            for text, (pll, count) in zip(part, pseudo_log_likelihoods(model, tokenizer, part, args.batch_tokens)):
                handle.write(json.dumps({"text": text, "pll": pll, "tokens": count, "scorer": args.model}) + "\n")
            handle.flush()
            LOGGER.info("%d/%d sentences", min(start + 50000, len(sentences)), len(sentences))
    partial.replace(args.output)


def self_check(model, tokenizer) -> None:
    good, bad = pseudo_log_likelihoods(model, tokenizer, ["i think we should go home now",
                                                          "i think we should go hum now"], 4096)
    assert good[0] > bad[0], (good, bad)  # the real word must score higher than a look-alike
    assert pseudo_log_likelihoods(model, tokenizer, [""], 4096) == [(0.0, 0)]


if __name__ == "__main__":
    main()
