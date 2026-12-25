"""FLARE-LLM (arXiv 2610.19559, MIT) on our crops: a comparison only, not part of the system.

FLARE's frozen encoder (flare_encoder.py; lips only, the face stream is zero), its projection, and Qwen2.5-7B with the
published LoRA, which reads the visual features directly. Input as in the authors' decoder: "A", one vector per frame,
"transcribe the video: ", <|endoftext|>; beam 30, temperature 1.2, best mean log probability per token. Not compared with
the authors' code. The LoRA and Qwen weights are not kept (VisualPhoneme/AUTOAVSR_PHONE_HEAD.md says where they are from).

OUTPUT, one row per clip: "beams" {view: [[text, score]...]} for the raw crop (the published recipe), the stabilised crop
and its mirror image, and "vote" [[text, mean score over the views]...] over their pooled sentences. Resumable.
"""
import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from VisualPhoneme.autoavsr_encoder import autoavsr_video_transform
from VisualPhoneme.evaluate_autoavsr_ctc import normalize_words
from VisualPhoneme.flare_encoder import load_flare_joint
from VisualPhoneme.multiview_nbest import make_views
from VisualPhoneme.thermal import ThermalGuard

LOGGER = logging.getLogger(__name__)
TEMPERATURE, LORA_SCALE = 1.2, 32 / 16
VIEWS = ("raw", "still", "still-mirror")


def load_llm(adapter: Path, qwen: Path):
    class Stub:
        def __setstate__(self, state):
            pass
    names = ("fairseq.data.dictionary.Dictionary", "fairseq.data.encoders.sentencepiece_bpe.SentencepieceBPE",
             "sentencepiece.SentencePieceProcessor")
    with torch.serialization.safe_globals([(type(n.rsplit(".")[-1], (Stub,), {}), n) for n in names]):
        state = torch.load(adapter, map_location="cpu", weights_only=True, mmap=True)["model"]
    projection = nn.Sequential(nn.Linear(768, 2048), nn.GELU(), nn.Linear(2048, 3584), nn.LayerNorm(3584))
    prefix = "modality_projection."
    projection.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
    llm = AutoModelForCausalLM.from_pretrained(qwen, dtype=torch.bfloat16).cuda().eval()
    weights, merged = dict(llm.named_parameters()), 0
    assert weights["lm_head.weight"] is not weights["model.embed_tokens.weight"], "lm_head has a LoRA of its own"
    for key, a in state.items():
        if key.endswith(".lora_A.default.weight"):
            b = state[key.replace("lora_A", "lora_B")]
            weight = weights[key.removeprefix("llm.base_model.model.").replace(".lora_A.default", "")]
            weight.data = (weight.data.float() + LORA_SCALE * b.cuda().float() @ a.cuda().float()).to(weight.dtype)
            merged += 1
    assert 2 * merged + 6 == len(state), f"{merged} LoRA pairs of {len(state)} tensors"
    return projection.cuda().eval(), llm


def log_probs(llm, hidden: torch.Tensor) -> torch.Tensor:
    return (llm.lm_head(hidden).float() / TEMPERATURE).log_softmax(-1)


def beam_search(llm, prefix: torch.Tensor, width: int, eos: int, limit: int) -> list[list[tuple[float, list[int]]]]:
    """prefix [views, length, dim] -> per view its finished sentences, best first; a finished one narrows the beam."""
    views = len(prefix)
    out = llm.model(inputs_embeds=prefix, use_cache=True)
    cache, steps = out.past_key_values, log_probs(llm, out.last_hidden_state[:, -1])
    beams, finished = [[(0.0, [])] for _ in range(views)], [[] for _ in range(views)]
    offsets = list(range(views))  # row of each view's first beam in steps and cache
    for step in range(1, limit + 1):
        rows, tokens, offset, fresh = [], [], 0, []
        for v in range(views):
            room, kept = width - len(finished[v]), []
            if room > 0 and beams[v]:
                total = steps[offsets[v]:offsets[v] + len(beams[v])] + torch.tensor(
                    [s for s, _ in beams[v]], device=steps.device)[:, None]
                scores, flat = total.flatten().topk(room)
                for score, index in zip(scores.tolist(), flat.tolist()):
                    parent, token = divmod(index, steps.shape[-1])
                    ids = beams[v][parent][1] + [token]
                    if token == eos:
                        finished[v].append((score / step, ids))
                    else:
                        kept.append((score, ids))
                        rows.append(offsets[v] + parent)
                        tokens.append(token)
            beams[v] = kept
            fresh.append(offset)
            offset += len(kept)
        if not rows:
            break
        cache.reorder_cache(torch.tensor(rows, device=steps.device))
        out = llm.model(input_ids=torch.tensor(tokens, device=steps.device)[:, None], past_key_values=cache, use_cache=True)
        cache, steps, offsets = out.past_key_values, log_probs(llm, out.last_hidden_state[:, -1]), fresh
    return [sorted(f or [(s / limit, ids) for s, ids in b], reverse=True) for f, b in zip(finished, beams)]


def rescore(llm, prefix: torch.Tensor, pool: list[list[int]]) -> list[float]:
    """Mean log probability per token of each sentence after one prefix [length, dim]."""
    longest, result = max(map(len, pool)), []
    for i in range(0, len(pool), 32):
        part = pool[i:i + 32]
        ids = torch.tensor([p + [0] * (longest - len(p)) for p in part], device=prefix.device)
        hidden = llm.model(inputs_embeds=torch.cat((prefix[None].expand(len(part), -1, -1),
                                                    llm.model.embed_tokens(ids[:, :-1])), 1), use_cache=False).last_hidden_state
        steps = log_probs(llm, hidden[:, len(prefix) - 1:]).gather(-1, ids[..., None])[..., 0]
        result += [steps[j, :len(p)].mean().item() for j, p in enumerate(part)]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, default=Path("checkpoints/pretrained/flare-large/model.pth"))
    parser.add_argument("--adapter", type=Path, required=True, help="lipreading_exp_2_large_face_lip_s2/.../checkpoint_4_60000.pt")
    parser.add_argument("--qwen", type=Path, required=True, help="Qwen2.5-7B (base)")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--rows", default=":", help="slice of the manifest, e.g. :800")
    parser.add_argument("--beam", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in args.manifest.open()]
    rows = rows[slice(*(int(x) if x else None for x in args.rows.split(":")))]
    lines = args.output.read_text().splitlines(keepends=True) if args.output.exists() else []
    if lines and not lines[-1].endswith("\n"):  # a killed run's half line
        lines.pop()
        args.output.write_text("".join(lines))
    done = {json.loads(line)["clip_id"] for line in lines}
    encoder = load_flare_joint(args.encoder)[0].encoder.cuda().eval()
    projection, llm = load_llm(args.adapter, args.qwen)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen)
    eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    embed = lambda ids: llm.model.embed_tokens(torch.tensor(ids, device="cuda")).float()
    text = lambda ids: " ".join(normalize_words(tokenizer.decode(ids, skip_special_tokens=True)))
    worst = 0.0
    with ThermalGuard(args.output.parent, True), torch.inference_mode(), args.output.open("a", buffering=1) as out:
        before, after = embed(tokenizer.encode("A")), embed(tokenizer.encode("transcribe the video: ") + [eos])
        for number, row in enumerate(rows):
            if row["clip_id"] in done:
                continue
            videos = make_views(np.load(args.data_root / row["video"], allow_pickle=False))[1][:len(VIEWS)]
            batch = torch.stack([autoavsr_video_transform(torch.from_numpy(v)) for v in videos]).cuda()
            features = torch.cat([projection(encoder(b[None], torch.tensor([len(b)]).cuda())) for b in batch])
            prefix = torch.cat([before.expand(len(VIEWS), -1, -1), features, after.expand(len(VIEWS), -1, -1)], 1).bfloat16()
            beams = beam_search(llm, prefix, args.beam, eos, min(200, prefix.shape[1]))
            pool = [list(p) for p in dict.fromkeys(tuple(ids) for beam in beams for _, ids in beam)]
            scores = np.array([rescore(llm, p, pool) for p in prefix])
            for beam, own in zip(beams, scores):  # self-check: the beam's scores recomputed without the cache
                worst = max(worst, abs(beam[0][0] - own[pool.index(beam[0][1])]))
            assert worst < 0.1, (row["clip_id"], worst)
            vote = sorted(zip(scores.mean(0).tolist(), pool), reverse=True)
            out.write(json.dumps({"clip_id": row["clip_id"],
                                  "beams": {n: [[text(ids), round(s, 4)] for s, ids in b] for n, b in zip(VIEWS, beams)},
                                  "vote": [[text(ids), round(s, 4)] for s, ids in vote]}) + "\n")
            if number % 100 == 0:
                LOGGER.info("%d/%d clips, largest score difference %.4f", number, len(rows), worst)
    LOGGER.info("done: %d clips", len(rows))


if __name__ == "__main__":
    main()
