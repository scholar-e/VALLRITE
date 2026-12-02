"""Score candidate sentences with a general language model for rescoring.

Collects every distinct normalized sentence from ranker ``scores.jsonl`` files
and writes ``{"text", "lm_logprob", "tokens", "scorer"}`` rows: the summed token log
probability of the lowercase sentence after a newline, under a causal LM read
from the local Hugging Face cache, or from a llama.cpp server (``--server``,
e.g. LM Studio's bundled llama-server on a GGUF). References are never read.
"""
import argparse
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from PhonemeDecoder.evaluate_qwen_direct import words
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)


@torch.inference_mode()
def sentence_log_probs(model, tokenizer, sentences: list[str], batch_size: int) -> Iterator[tuple[float, int]]:
    """Sum of log P(token | newline, earlier tokens) over each sentence's tokens, yielded in order."""
    prefix = tokenizer("\n", add_special_tokens=False)["input_ids"]
    for start in range(0, len(sentences), batch_size):
        chunk = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in sentences[start:start + batch_size]]
        ids = [prefix + tokens for tokens in chunk]
        width = max(len(row) for row in ids)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        batch = torch.tensor([row + [pad] * (width - len(row)) for row in ids], device=model.device)
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids], device=model.device)
        log_probs = model(input_ids=batch, attention_mask=mask).logits[:, :-1].float().log_softmax(-1)
        picked = log_probs.gather(-1, batch[:, 1:, None])[..., 0]
        for slot, tokens in enumerate(chunk):
            span = picked[slot, len(prefix) - 1:len(prefix) - 1 + len(tokens)]
            yield float(span.sum()), len(tokens)


def _post(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def server_log_probs(url: str, sentences: list[str], workers: int = 4, post=_post) -> Iterator[tuple[float, int]]:
    """Same quantity from llama-server, which returns no prompt log-probs: a token-ID grammar forces
    generation of the sentence's own tokens, and n_probs reports each one's pre-sampling log-prob.
    Results are yielded in input order as they finish."""
    def one(text: str) -> tuple[float, int]:
        ids = post(f"{url}/tokenize", {"content": text})["tokens"]
        out = post(f"{url}/completion", {
            "prompt": "\n", "grammar": "root ::= " + " ".join(f"<[{i}]>" for i in ids), "n_predict": len(ids),
            "temperature": 0, "n_probs": 1, "post_sampling_probs": False, "cache_prompt": True})
        probs = out["completion_probabilities"]
        assert len(probs) == len(ids), (text, len(probs), len(ids))
        return sum(p["logprob"] for p in probs), len(ids)
    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(one, sentences)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--server", help="llama-server base URL (e.g. http://127.0.0.1:8091); --model is then ignored")
    parser.add_argument("--workers", type=int, default=4, help="--server: concurrent requests (match -np)")
    parser.add_argument("--skip", type=Path, nargs="*", default=[], help="earlier outputs: only score sentences they lack")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s",
                        force=True)
    sentences = sorted({" ".join(words(json.loads(line)["text"])) for path in args.scores
                        for line in path.read_text().splitlines() if line.strip()})
    # Rows go to <output>.partial as they finish (a rerun resumes there); the rename marks completion,
    # so callers that test for <output> never see a partial file.
    partial = args.output.with_name(args.output.name + ".partial")
    scorer = args.server or args.model
    done = completed_texts(partial, scorer)
    done |= {json.loads(line)["text"] for path in args.skip for line in path.read_text().splitlines() if line.strip()}
    remaining = sorted((s for s in sentences if s and s not in done), key=len)  # similar lengths per batch
    LOGGER.info("%d distinct sentences to score (%d already in %s)", len(remaining), len(done), partial)
    if remaining:
        if args.server:
            scored = server_log_probs(args.server, remaining, args.workers)
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=".cache/huggingface/hub",
                                                      local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=".cache/huggingface/hub",
                                                         local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
            scored = sentence_log_probs(model, tokenizer, remaining, args.batch_size)
        with ThermalGuard(args.output.parent, True), partial.open("a") as handle:
            for text, (logprob, count) in zip(remaining, scored, strict=True):
                handle.write(json.dumps({"text": text, "lm_logprob": logprob, "tokens": count,
                                         "scorer": scorer}) + "\n")
                handle.flush()
    partial.replace(args.output)
    LOGGER.info("wrote %s", args.output)


def completed_texts(path: Path, scorer: str) -> set[str]:
    """Texts already scored in ``path`` by the same scorer; a truncated last line is dropped."""
    if not path.exists():
        return set()
    text = path.read_text()
    if text and not text.endswith("\n"):  # killed mid-write
        text = text[:text.rfind("\n") + 1]
        path.write_text(text)
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if any(row.get("scorer") != scorer for row in rows):
        raise SystemExit(f"{path} holds scores from another scorer; delete it or use a new --output")
    return {row["text"] for row in rows}


if __name__ == "__main__":
    main()
