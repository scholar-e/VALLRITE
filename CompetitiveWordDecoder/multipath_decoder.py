"""Multi-path decoding: the 9B reads five phone paths at once and writes one sentence.

``build``: synthetic training rows (option A). Each transcript gets a centre path from head C's measured rank-one
error profile (``matched_phone_noise``) and four variants of it from a second profile, measured on test-select
between the first path shown and each other path shown (so variants differ from the centre the way real shown
paths differ from each other). "Clean" rows use the reference as the centre. Test transcripts are excluded.

``generate``: one greedy sentence per test clip from the real pooled paths (head C + two attention decoders,
interleaved by rank, five distinct), with its decoder log probability.

``evaluate``: standalone WER, then the sentence joins the 60-path pool (``pooled_rescoring``) with a ``multipath``
indicator feature; weights fitted on test-select, test-report scored once against the pool without it.
"""
import argparse
import json
import logging
from pathlib import Path
import random

from CompetitiveWordDecoder import pooled_rescoring as pooled
from CompetitiveWordDecoder import posterior_rescoring as rescoring
from CompetitiveWordDecoder.evaluate_vallr_qwen import words
from CompetitiveWordDecoder.matched_phone_noise import NoiseModel, estimate_profile
from CompetitiveWordDecoder.train_vallr_clean import edit_distance
from VisualPhoneme.data import PHONE_TO_ID
from VisualPhoneme.evaluate_autoavsr_ctc import edit_counts
from VisualPhoneme.prepare_lrs3 import transcript_phones

LOGGER = logging.getLogger(__name__)
SOURCE_PATHS = {"headC": Path("checkpoints/posterior-headC-20261106/phones20"),
                "attention1": Path("checkpoints/phone-attention-20261130"),
                "attention2": Path("checkpoints/phone-attention-seed2-20261130")}
SHOWN = 5


def shown_paths(per_source: list[list[list[str]]], count: int = SHOWN) -> list[list[str]]:
    """Interleave sources by rank (head C 1, attention1 1, attention2 1, head C 2, ...), keeping distinct paths."""
    shown = []
    for rank in range(max(map(len, per_source))):
        for paths in per_source:
            if rank < len(paths) and paths[rank] not in shown:
                shown.append(paths[rank])
                if len(shown) == count:
                    return shown
    return shown


def prompt(paths: list[list[str]]) -> str:
    lines = "\n".join(f"{i}. {' '.join(p)}" for i, p in enumerate(paths, 1))
    return f"<S2S>\n<PHONEMES>\n{lines}\n</PHONEMES>\n<TEXT>\n"


def load_shown(half: str, directories=tuple(SOURCE_PATHS.values())) -> list[dict]:
    sources = [{(r := json.loads(line))["clip_id"]: r for line in (d / half / "phone-hypotheses.jsonl").open()}
               for d in directories]
    return [{"clip_id": clip_id, "reference_phones": row["reference_phones"],
             "reference": words(" ".join(row["reference_words"])),
             "shown": shown_paths([[h["phones"] for h in s[clip_id]["phone_hypotheses"]] for s in sources])}
            for clip_id, row in sources[0].items()]


def variants(centre: list[str], model: NoiseModel, rng: random.Random, count: int) -> list[list[str]]:
    out = [centre]
    for _ in range(20 * count):  # resample duplicates; real shown paths are always distinct
        candidate = model.corrupt(centre, rng)[0]
        if candidate not in out:
            out.append(candidate)
        if len(out) == count:
            break
    return out


def build(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    select = load_shown("select")
    centre_profile = estimate_profile([{"reference_phones": r["reference_phones"],
                                        "phone_hypotheses": [{"phones": r["shown"][0]}]} for r in select])
    variant_profile = estimate_profile([{"reference_phones": r["shown"][0], "phone_hypotheses": [{"phones": p}]}
                                        for r in select for p in r["shown"][1:]])
    centre_model, variant_model = NoiseModel(centre_profile), NoiseModel(variant_profile)
    excluded = {" ".join(words(json.loads(line)["transcript"]))
                for line in Path("datasets/lrs3/manifests/test.jsonl").read_text().splitlines()}
    candidates, seen = [], set()
    for line in args.train_manifest.read_text().splitlines():
        row = json.loads(line)
        text = " ".join(words(row["transcript"]))
        if text and text not in excluded and text not in seen and not row.get("unknown_words") and len(text.split()) > 1:
            seen.add(text)
            candidates.append(row)
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    splits = {"train": (0, args.noisy, args.clean), "validation": (args.noisy + args.clean, args.validation, args.validation)}
    stats = {"centre_phone_error_rate": centre_profile["phone_error_rate"],
             "variant_phone_error_rate": variant_profile["phone_error_rate"]}
    for split, (start, noisy, clean) in splits.items():
        rows = candidates[start:start + noisy + clean]
        edits = phones = 0
        with (args.output / f"{split}.jsonl").open("w") as handle:
            for index, row in enumerate(rows):
                kind = "noisy" if index < noisy else "clean"
                centre = centre_model.corrupt(row["phonemes"], rng)[0] if kind == "noisy" else row["phonemes"]
                paths = variants(centre, variant_model, rng, SHOWN)
                if kind == "noisy":
                    edits += sum(edit_counts(row["phonemes"], centre))
                    phones += len(row["phonemes"])
                handle.write(json.dumps({"prompt": prompt(paths), "target": " ".join(words(row["transcript"])),
                                         "unknown_words": 0, "clip_id": row["clip_id"], "input_kind": kind}) + "\n")
        stats[split] = {"rows": len(rows), "noisy_centre_phone_error_rate": edits / phones}
    (args.output / "metadata.json").write_text(json.dumps({"version": "multipath-synthetic-v1", "seed": args.seed,
                                                           **stats}, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def build_real(args) -> None:
    """Option B rows: the five shown paths come from real decoders on noise-degraded training features."""
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_shown("", [args.real_paths / name for name in SOURCE_PATHS])
    splits = {"train": rows[:-args.validation], "validation": rows[-args.validation:]}
    stats = {}
    for split, chosen in splits.items():
        with (args.output / f"{split}.jsonl").open("w") as handle:
            for row in chosen:
                handle.write(json.dumps({"prompt": prompt(row["shown"]), "target": " ".join(row["reference"]),
                                         "unknown_words": 0, "clip_id": row["clip_id"], "input_kind": "real"}) + "\n")
        first = sum(sum(edit_counts(r["reference_phones"], r["shown"][0])) for r in chosen)
        stats[split] = {"rows": len(chosen), "first_path_phone_error_rate":
                        first / sum(len(r["reference_phones"]) for r in chosen)}
    (args.output / "metadata.json").write_text(json.dumps({"version": "multipath-real-v1", "source": str(
        args.real_paths), **stats}, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def generate(args) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from CompetitiveWordDecoder.train_vallr_clean import adapter_base
    from VisualPhoneme.thermal import ThermalGuard
    base, revision, dtype = adapter_base(args.adapter)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True)
    tokenizer.padding_side, tokenizer.pad_token = "left", tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, cache_dir=".cache/huggingface/hub",
                                                 local_files_only=True, dtype=dtype, attn_implementation="sdpa").cuda()
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["clip_id"] for line in args.output.read_text().splitlines()} if args.output.exists() else set()
    with ThermalGuard(args.output.parent, True), args.output.open("a") as handle, torch.inference_mode():
        for half in ("select", "report"):
            clips = [c for c in load_shown(half) if c["clip_id"] not in done]  # resume after a crash
            for start in range(0, len(clips), args.batch_size):
                batch = clips[start:start + args.batch_size]
                inputs = tokenizer([prompt(c["shown"]) for c in batch], add_special_tokens=False, padding=True,
                                   return_tensors="pt").to(model.device)
                out = model.generate(**inputs, do_sample=False, max_new_tokens=96, pad_token_id=tokenizer.pad_token_id,
                                     eos_token_id=tokenizer.eos_token_id, output_scores=True, return_dict_in_generate=True)
                new_ids = out.sequences[:, inputs["input_ids"].shape[1]:]
                # per-step log-softmax: stacking all steps over the full vocabulary ran out of GPU memory
                steps = torch.stack([torch.log_softmax(s.float(), -1).gather(1, new_ids[:, i:i + 1])[:, 0]
                                     for i, s in enumerate(out.scores)], 1)
                for clip, ids, scores in zip(batch, new_ids, steps):
                    keep = ids != tokenizer.pad_token_id
                    handle.write(json.dumps({"clip_id": clip["clip_id"], "half": half,
                                             "text": tokenizer.decode(ids[keep], skip_special_tokens=True).strip(),
                                             "decoder_log_probability": float(scores[keep].sum())}) + "\n")
                LOGGER.info("%s %d/%d", half, start + len(batch), len(clips))


def add_multipath(clips: list[dict], outputs: dict, posteriors: dict, lm: dict) -> None:
    """Mark the pool group equal to the multi-path sentence, or add it as a new group."""
    for clip in clips:
        for group in clip["groups"]:
            group["multipath"] = 0.0
        key = words(outputs[clip["clip_id"]])
        match = next((g for g in clip["groups"] if g["words"] == key), None)
        if match is None and key and " ".join(key) in lm:
            phones, unknown, _ = transcript_phones(" ".join(key))
            # shortcut: a new sentence has no 9B single-path decodes; it gets the clip's lowest ranker/decoder values
            match = {"words": key, "first_index": len(clip["groups"]), "errors": edit_distance(clip["reference"], key),
                     "ctc": rescoring.ctc_log_likelihood(posteriors[clip["clip_id"]], [PHONE_TO_ID[p] for p in phones]),
                     "ranker": min(g["ranker"] for g in clip["groups"]), "words_count": len(key),
                     "unknown": len(unknown), "lm": lm[" ".join(key)], "sources": 0,
                     "decoder": min(g["decoder"] for g in clip["groups"])}
            clip["groups"].append(match)
        if match is not None:
            match["multipath"] = 1.0


def evaluate(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.generations.read_text().splitlines()]
    outputs = {r["clip_id"]: r["text"] for r in rows}
    posteriors = rescoring.phone_posteriors(args.head, args.features)
    lm = pooled.read_lm(args.lm9b)
    result = {}
    halves = {half: pooled.load_half(half, posteriors, lm) for half in ("select", "report")}
    for half, clips in halves.items():
        result[f"standalone_{half}"] = sum(edit_distance(c["reference"], words(outputs[c["clip_id"]])) for c in clips) / sum(
            len(c["reference"]) for c in clips)
    base_weights, _ = pooled.fit(halves["select"], pooled.VARIANTS["decoder+sources"])
    report_base = pooled.chosen(halves["report"], base_weights)
    for clips in halves.values():
        add_multipath(clips, outputs, posteriors, lm)
    rescoring.COLUMNS["multipath"] = "multipath"
    rescoring.GRID["multipath"] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
    weights, errors = pooled.fit(halves["select"], pooled.VARIANTS["decoder+sources"] + ("multipath",))
    picked = pooled.chosen(halves["report"], weights)
    count = lambda clips: sum(len(c["reference"]) for c in clips)
    result.update(weights=weights, select_wer=errors / count(halves["select"]),
                  report_wer=sum(edit_distance(c["reference"], p) for c, p in zip(halves["report"], picked)) / count(halves["report"]),
                  report_without=sum(edit_distance(c["reference"], p) for c, p in zip(halves["report"], report_base)) / count(halves["report"]),
                  vs_pool=pooled.compare(halves["report"], picked, report_base),
                  new_sentences={h: sum(c["groups"][-1].get("sources") == 0 for c in clips) for h, clips in halves.items()})
    LOGGER.info("%s", json.dumps(result, default=str))
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "real", "generate", "evaluate"))
    parser.add_argument("--train-manifest", type=Path, default=Path("datasets/lrs3/manifests/autoavsr/train.jsonl"))
    parser.add_argument("--noisy", type=int, default=8000)
    parser.add_argument("--clean", type=int, default=2000)
    parser.add_argument("--validation", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--real-paths", type=Path, help="export_degraded_paths output (mode real)")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--generations", type=Path)
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-masked-20261106/best.pt"))
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102/test"))
    parser.add_argument("--lm9b", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True)
    {"build": build, "real": build_real, "generate": generate, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
