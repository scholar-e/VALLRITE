"""Learned reranker trained on the Seamless candidate lists, scored once on all 1,321 test clips.

The six-weight grid rescorer fitted on Seamless (29.66% cross-fitted) stopped improving from 2,000 to 9,916 fitting
clips while the pool oracle is ~18%, so the limit is the chooser, not its data. Here each candidate sentence gets
~35 features: the grid's evidence, per-source decoder and phone path scores, rank, length fit, and consensus with the
other candidates; a softmax over the clip's candidates (linear or MLP) is trained to minimise expected word errors
(as learned_reranker.py). Model and L2 are chosen by 5-fold cross-validation on Seamless; no test clip is used for
fitting, so the test number is clean. Compared with the grid fitted on the same Seamless clips.
"""
import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from CompetitiveWordDecoder import learned_reranker as learned
from CompetitiveWordDecoder import pooled_rescoring as pooled
from CompetitiveWordDecoder import posterior_rescoring as rescoring
from CompetitiveWordDecoder.train_vallr_clean import edit_distance
from VisualPhoneme.blank_losses import expected_phone_count
from VisualPhoneme.data import PHONE_TO_ID
from VisualPhoneme.prepare_lrs3 import transcript_phones
from VisualPhoneme.train_autoavsr_phone_head import Split, build_head
from VisualPhoneme.train_phone_attention import PhoneAttention, teacher_batch

LOGGER = logging.getLogger(__name__)
P = "checkpoints/decoder-qwen9b-headC-pretrainall-20261207-pipeline"
A = "checkpoints/phone-attention-pretrainall-20261207-pipeline9b"
B = "checkpoints/phone-attention-pretrainall-seed2-20261207-pipeline9b"
EXTRA = {"new-headC": Path(P), "new-attention1": Path(A), "new-attention2": Path(B)}
B0 = "datasets/seamless-interaction/prepared/batch0000/features/train"
B1 = "datasets/seamless-interaction/prepared/batch0001/features/train"
SETS = {"seamless": B0, "seamless-b0r": B0, "seamless-b1a": B1, "seamless-b1b": B1}
# Same files and order as tools/run-seamless-fit (the last duplicate sentence wins in read_lm).
LM_FILES = ["checkpoints/phone-attention-union60/lm-scores.jsonl"] + [f"{d}/lm-scores.jsonl" for d in (P, A, B)] + [
    f"checkpoints/{d}/lm-{name}.jsonl" for name in SETS for d in (
        "decoder-qwen9b-headC-20261126-pipeline", "decoder-qwen9b-headC-pretrainall-20261207-pipeline",
        "phone-attention-20261130-pipeline9b", "phone-attention-seed2-20261130-pipeline9b",
        "phone-attention-pretrainall-20261207-pipeline9b", "phone-attention-pretrainall-seed2-20261207-pipeline9b")]
GRID_WEIGHTS = {"ctc": 1.0, "decoder": 3.0, "words": 1.5, "unknown": -5.0, "lm": 1.0, "sources": 0.5}  # 9,916-clip fit
SOURCE_NAMES = list(pooled.SOURCES) + list(EXTRA)
NAMES = ["ctc", "ctc_per_phone", "infeasible", "decoder", "lm", "lm_per_word", "words_count", "unknown", "sources",
         "log_paths", "log_first", "empty", "phone_gap", "abs_phone_gap", "grid", "log_grid_rank", "consensus"] + [
    f"{s}_{kind}" for s in SOURCE_NAMES for kind in ("present", "decoder", "path")]
MLM = []  # per --mlm file: text -> (pll, tokens); each adds two "pll" features
AGREE = {}  # --agreement: clip_id -> Auto-AVSR word N-best as [(score, phone ids)]; adds three features
DROPS = {  # --drop: feature group -> (grid terms, columns; a leading "_" matches the per-source columns)
    "lm": (["lm"], ["lm", "lm_per_word"]), "decoder": (["decoder"], ["decoder", "_decoder"]),
    "ctc": (["ctc"], ["ctc", "ctc_per_phone", "infeasible", "phone_gap", "abs_phone_gap"]),
    "beam": ([], ["_path", "log_first"]), "consensus": ([], ["consensus"])}
DROPPED = []  # column names of the dropped groups: zeroed, and a constant column carries nothing
TOP = 30  # consensus against the grid's top candidates only (pairwise edit distances are the slow part)
CONFIGS = [(hidden, l2) for hidden in (0, 16, 64) for l2 in (1e-4, 1e-3, 1e-2)]


def phone_distances(candidates: list[list[int]], hypothesis: list[int]) -> np.ndarray:
    """Edit distance from every candidate to one hypothesis; the DP row is vectorised over candidates."""
    lengths = np.array([len(c) for c in candidates])
    padded = np.full((len(candidates), max(lengths.max(), 1)), -1)
    for i, c in enumerate(candidates):
        padded[i, :len(c)] = c
    columns = np.arange(padded.shape[1] + 1)
    row = np.tile(columns, (len(candidates), 1))
    for i, phone in enumerate(hypothesis, 1):
        new = np.full_like(row, i)
        new[:, 1:] = np.minimum(row[:, 1:] + 1, row[:, :-1] + (padded != phone))
        row = np.minimum.accumulate(new - columns, axis=1) + columns  # insertions: min over k<=j of new[k] + j - k
    return row[np.arange(len(candidates)), lengths]


def agreement(clip: dict) -> list[list[float]]:
    """Per candidate: phone distance to Auto-AVSR's 1-best (minus the clip's least), least over its N-best, and
    N-best-posterior-weighted mean. Distances are divided by the longer phone string."""
    nbest = AGREE[clip["clip_id"]]  # a missing clip fails loudly
    phones = [[PHONE_TO_ID[p] for p in transcript_phones(" ".join(g["words"]))[0]] for g in clip["groups"]]
    lengths = np.array([len(p) for p in phones])
    d = np.stack([phone_distances(phones, h) / np.maximum(np.maximum(lengths, len(h)), 1) for _, h in nbest], 1)
    weights = np.array(learned.softmax([score for score, _ in nbest]))
    return np.stack([d[:, 0] - d[:, 0].min(), d.min(1), d @ weights], 1).tolist()


@torch.inference_mode()
def attention_evidence(model: PhoneAttention, split: Split, clips: list[dict]) -> None:
    """group["attention"]: teacher-forced log probability of the candidate's dictionary phones (and the end mark)
    under a phone attention decoder. Adds two features."""
    index = {row["clip_id"]: i for i, row in enumerate(split.rows)}
    for clip in clips:
        features, lengths, _, _ = split.batch([index[clip["clip_id"]]], model.head.upsample)
        _, memory, padding = model.encode(features, lengths // model.head.upsample)
        phones = [[PHONE_TO_ID[p] for p in transcript_phones(" ".join(g["words"]))[0]] for g in clip["groups"]]
        inputs, targets = teacher_batch(phones, "cpu")
        logits = model.decode(inputs, memory.expand(len(phones), -1, -1), padding.expand(len(phones), -1)).float()
        logits[..., 0] = -math.inf  # the blank is never a decoder output
        steps = logits.log_softmax(-1).gather(-1, targets.clamp_min(0)[..., None])[..., 0]
        scores = steps.masked_fill(targets < 0, 0.0).sum(1)  # padded steps gather the blank's -inf
        if clip is clips[0]:  # self-check: padding to the longest candidate does not change a shorter one's score
            short = min(range(len(phones)), key=lambda i: len(phones[i]))
            alone = model.decode(inputs[short:short + 1, :len(phones[short]) + 1], memory, padding).float()
            alone[..., 0] = -math.inf
            alone = alone.log_softmax(-1).gather(-1, targets[short:short + 1, :len(phones[short]) + 1, None]).sum()
            assert abs(float(alone) - float(scores[short])) < 1e-3, (float(alone), float(scores[short]))
        for group, score in zip(clip["groups"], scores.tolist()):
            group["attention"] = score


def clip_features(clip: dict, expected_phones: float) -> torch.Tensor:
    groups = clip["groups"]
    finite = [g["ctc"] for g in groups if math.isfinite(g["ctc"])] or [0.0]
    ctc = [g["ctc"] if math.isfinite(g["ctc"]) else min(finite) - 20.0 for g in groups]
    grid = [sum(w * (c if f == "ctc" else g[rescoring.COLUMNS[f]]) for f, w in GRID_WEIGHTS.items())
            for g, c in zip(groups, ctc)]
    order = sorted(range(len(groups)), key=lambda i: (-grid[i], groups[i]["first_index"]))
    rank = {i: r for r, i in enumerate(order)}
    top = order[:TOP]
    weights = learned.softmax([grid[i] for i in top])
    best = {s: [max((g["by_source"][s][k] for g in groups if s in g["by_source"]), default=0.0) for k in (0, 1)]
            for s in SOURCE_NAMES}
    rows = []
    for i, g in enumerate(groups):
        words = max(g["words_count"], 1)
        row = [ctc[i] - max(ctc), ctc[i] / max(g["phones"], 1), float(not math.isfinite(g["ctc"])),
               g["decoder"] - max(h["decoder"] for h in groups), g["lm"] - max(h["lm"] for h in groups),
               g["lm"] / words, g["words_count"], g["unknown"], g["sources"], math.log(g["paths"]),
               math.log1p(g["first_index"]), float(not g["words"]), g["phones"] - expected_phones,
               abs(g["phones"] - expected_phones), grid[i] - grid[order[0]], math.log1p(rank[i]),
               sum(w * edit_distance(g["words"], groups[j]["words"]) / max(len(g["words"]), len(groups[j]["words"]), 1)
                   for w, j in zip(weights, top))]
        for s in SOURCE_NAMES:  # absent: 0 present and a fixed -30 gap below the source's best
            value = g["by_source"].get(s)
            row += [1.0, value[0] - best[s][0], value[1] - best[s][1]] if value else [0.0, -30.0, -30.0]
        for table in MLM:
            score = lambda h: table[" ".join(h["words"])] if h["words"] else (0.0, 0)  # a missing one fails loudly
            pll, tokens = score(g)
            row += [pll - max(score(h)[0] for h in groups), pll / max(tokens, 1)]
        rows.append(row)
    if AGREE:
        rows = [row + extra for row, extra in zip(rows, agreement(clip))]
    if "attention" in groups[0]:
        best = max(g["attention"] for g in groups)
        rows = [row + [g["attention"] - best, g["attention"] / (g["phones"] + 1)] for row, g in zip(rows, groups)]
    return torch.tensor(rows, dtype=torch.float32)


def featurise(clips: list[dict], posteriors: dict) -> list[dict]:
    for clip in clips:
        logits = posteriors[clip["clip_id"]]
        expected = float(expected_phone_count(logits[:, None], torch.tensor([len(logits)]))[0])
        clip["x"] = clip_features(clip, expected)
        clip["x"][:, [i for i, n in enumerate(NAMES) if any(n == d or d[0] == "_" and n.endswith(d) for d in DROPPED)]] = 0.0
        clip["errors"] = torch.tensor([float(g["errors"]) for g in clip["groups"]])
    return clips


class Net(nn.Module):
    def __init__(self, hidden: int, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.net = (nn.Linear(len(NAMES), 1) if not hidden
                    else nn.Sequential(nn.Linear(len(NAMES), hidden), nn.Tanh(), nn.Linear(hidden, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)[..., 0]


def pad(clips: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(c["groups"]) for c in clips)
    x, errors = torch.zeros(len(clips), width, len(NAMES)), torch.zeros(len(clips), width)
    mask = torch.zeros(len(clips), width, dtype=torch.bool)
    for i, c in enumerate(clips):
        n = len(c["groups"])
        x[i, :n], errors[i, :n], mask[i, :n] = c["x"], c["errors"], True
    return x, errors, mask


def train(clips: list[dict], hidden: int, l2: float, steps: int = 500, seed: int = 0) -> Net:
    torch.manual_seed(seed)
    x, errors, mask = pad(clips)
    flat = x[mask]
    net = Net(hidden, flat.mean(0), flat.std(0).clamp_min(1e-6))
    words = sum(len(c["reference"]) for c in clips)
    optimiser = torch.optim.Adam(net.parameters(), lr=0.03 if not hidden else 0.01)
    for _ in range(steps):
        probabilities = net(x).masked_fill(~mask, -math.inf).softmax(-1)
        loss = (probabilities * errors).sum() / words  # expected WER of the softmax choice
        loss = loss + l2 * sum((p ** 2).sum() for name, p in net.named_parameters() if "weight" in name)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return net.eval()


@torch.no_grad()
def choose(net: Net, clips: list[dict]) -> list[list[str]]:
    return [max(zip(net(c["x"]).tolist(), c["groups"]), key=lambda p: (p[0], -p[1]["first_index"]))[1]["words"]
            for c in clips]


@torch.no_grad()
def top_list(clip: dict, net: Net, k: int, split: str) -> str:
    scores = net(clip["x"]).tolist()
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], clip["groups"][i]["first_index"]))[:k]
    return json.dumps({"split": split, "clip_id": clip["clip_id"], "reference": " ".join(clip["reference"]),
                       "candidates": [{"text": " ".join(clip["groups"][i]["words"]), "score": scores[i],
                                       "errors": clip["groups"][i]["errors"],
                                       "sources": clip["groups"][i]["sources"]} for i in order]})


def wer(clips: list[dict], picks: list[list[str]]) -> float:
    return sum(edit_distance(c["reference"], p) for c, p in zip(clips, picks)) / sum(len(c["reference"]) for c in clips)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=Path("checkpoints/autoavsr-phone-C-pretrainall-20261207/best.pt"))
    parser.add_argument("--features", type=Path, default=Path("checkpoints/autoavsr-features-20261102/test"))
    parser.add_argument("--hypotheses", type=Path, default=Path("checkpoints/posterior-headC-20261106/phones20"))
    parser.add_argument("--test-hypotheses", type=Path, default=pooled.HYPOTHESES, help="clip lists and references "
                        "of the two test halves (another test set: its clips as select, an empty report)")
    parser.add_argument("--limit", type=int, help="smoke test: first N clips of each set")
    parser.add_argument("--fit-sets", nargs="+", default=list(SETS), choices=list(SETS), help="Seamless sets to fit on")
    parser.add_argument("--seamless-features", type=Path, nargs=2, metavar=("BATCH0", "BATCH1"), help="cached "
                        "encoder features of the Seamless fitting clips, if not the stored crops' (e.g. picked crops)")
    parser.add_argument("--mlm", type=Path, nargs="+", default=[], help="mlm_sentence_scores.py output: add masked-LM PLL features")
    parser.add_argument("--agreement", type=Path, help="export_autoavsr_word_nbest.py nbest.jsonl: add phone-"
                        "agreement features with Auto-AVSR's word N-best (only its dictionary phones are used)")
    parser.add_argument("--extra-source", nargs="+", default=[], metavar="NAME=PIPELINE_DIR", help="further pool "
                        "sources: 9B pipeline directories with phones20/SET/decodeK/ranked and lm-*.jsonl")
    parser.add_argument("--attention", type=Path, help="train_phone_attention.py output directory: add its decoder's "
                        "teacher-forced score of each candidate's phones as evidence")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="keep only these pool sources")
    parser.add_argument("--drop-capped", action="store_true", help="leave out 9B generations that ran into the "
                        "token cap (runaway repeats: one such pick adds hundreds of errors)")
    parser.add_argument("--drop", nargs="+", default=[], choices=list(DROPS), help="ablation: remove feature groups "
                        "(lm: 9B LM; decoder: the 9B ranker pass; ctc: head C's evidence; beam: the phone path scores)")
    parser.add_argument("--baseline", type=Path, help="earlier test-selected.jsonl to compare the test picks with")
    parser.add_argument("--config", help='skip CV and use this configuration, e.g. "hidden=16 l2=0.0001"')
    parser.add_argument("--dump", type=int, metavar="K", help="write lists.jsonl: each clip's top K candidates by "
                        "reranker score (Seamless: out-of-fold scores; test: the model trained on all Seamless)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "reranker.log"), logging.StreamHandler()])
    for name, directory in (item.split("=") for item in args.extra_source):  # before the --mlm names: row order
        EXTRA[name] = Path(directory)
        SOURCE_NAMES.append(name)
        NAMES.extend(f"{name}_{kind}" for kind in ("present", "decoder", "path"))
        LM_FILES.extend(str(path) for path in sorted(Path(directory).glob("lm-*.jsonl")))
    for group in args.drop:
        GRID_WEIGHTS.update(dict.fromkeys(DROPS[group][0], 0.0))
        DROPPED.extend(DROPS[group][1])
    pooled.SOURCES.update(EXTRA)
    pooled.DROP_CAPPED = args.drop_capped
    for name in [] if not args.only else [s for s in SOURCE_NAMES if s not in args.only]:
        del pooled.SOURCES[name]
        SOURCE_NAMES.remove(name)
        for kind in ("present", "decoder", "path"):
            NAMES.remove(f"{name}_{kind}")
    assert pooled.SOURCES, "--only left no source"
    for number, path in enumerate(args.mlm):
        MLM.append({(r := json.loads(line))["text"]: (r["pll"], r["tokens"]) for line in path.open()})
        NAMES.extend([f"pll{number}", f"pll{number}_per_token"])
    if args.agreement:
        for r in map(json.loads, args.agreement.open()):
            AGREE[r["clip_id"]] = [(h["score"], [PHONE_TO_ID[p] for p in h["phones"]]) for h in r["nbest"]]
        NAMES.extend(["agree_first", "agree_least", "agree_mean"])
    lm = pooled.read_lm([Path(p) for p in LM_FILES])
    attention = None
    if args.attention:
        checkpoint = torch.load(args.attention / "best.pt", map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        attention = PhoneAttention(build_head(config["head_config"], 768), config["decoder_layers"],
                                   config["head_config"]["dropout"]).eval()
        attention.load_state_dict(checkpoint["model"])
        NAMES.extend(["attention", "attention_per_phone"])

    def evidence(clips: list[dict], directory: Path) -> list[dict]:
        if attention:
            attention_evidence(attention, Split(directory, torch.device("cpu")), clips)
        return clips

    if args.seamless_features:
        SETS.update({name: str(args.seamless_features[directory == B1]) for name, directory in SETS.items()})
    posteriors = rescoring.phone_posteriors(args.head, args.features)
    test = sum((pooled.load_half(h, posteriors, lm, args.test_hypotheses)[:args.limit] for h in ("select", "report")), [])
    test = featurise(evidence(test, args.features), posteriors)
    seamless, cache = [], {}
    for name, directory in ((name, SETS[name]) for name in args.fit_sets):
        cache.setdefault(directory, rescoring.phone_posteriors(args.head, Path(directory)))
        seamless += featurise(evidence(pooled.load_half(name, cache[directory], lm, args.hypotheses)[:args.limit],
                                       Path(directory)), cache[directory])
    LOGGER.info("%d Seamless clips, %d test clips, %.1f candidates each, %d features", len(seamless), len(test),
                sum(len(c["groups"]) for c in seamless) / len(seamless), len(NAMES))
    grid_picks = pooled.chosen(test, GRID_WEIGHTS)
    result = {"features": NAMES, "grid_weights": GRID_WEIGHTS, "test_grid_wer": wer(test, grid_picks),
              "test_oracle": sum(min(g["errors"] for g in c["groups"]) for c in test) / sum(
                  len(c["reference"]) for c in test), "cv_seamless": {}}
    folds = learned.folds(len(seamless), 5)
    result["cv_seamless"]["grid"] = wer(seamless, pooled.chosen(seamless, GRID_WEIGHTS))  # in-sample for the grid
    for hidden, l2 in [] if args.config else CONFIGS:
        picks = [None] * len(seamless)
        for held in folds:
            held_set = set(held)
            net = train([c for i, c in enumerate(seamless) if i not in held_set], hidden, l2)
            for i, p in zip(held, choose(net, [seamless[i] for i in held])):
                picks[i] = p
        result["cv_seamless"][f"hidden={hidden} l2={l2:g}"] = wer(seamless, picks)
        LOGGER.info("CV hidden=%d l2=%g: %.2f%% (grid in-sample %.2f%%)", hidden, l2,
                    100 * wer(seamless, picks), 100 * result["cv_seamless"]["grid"])
    chosen = args.config or min((k for k in result["cv_seamless"] if k != "grid"), key=result["cv_seamless"].get)
    hidden, l2 = (float(part.split("=")[1]) for part in chosen.split())
    net = train(seamless, int(hidden), l2)
    picks = choose(net, test)
    result.update(chosen=chosen, test_wer=wer(test, picks), vs_grid=pooled.compare(test, picks, grid_picks))
    LOGGER.info("chosen %s; test (all %d clips) %.2f%% vs grid %.2f%% (oracle %.2f%%): %s", chosen, len(test),
                100 * result["test_wer"], 100 * result["test_grid_wer"], 100 * result["test_oracle"],
                result["vs_grid"])
    if args.baseline:
        old = {(r := json.loads(line))["clip_id"]: r["text"].split() for line in args.baseline.open()}
        result["vs_baseline"] = pooled.compare(test, picks, [old[c["clip_id"]] for c in test])
        LOGGER.info("vs %s: %s", args.baseline, result["vs_baseline"])
    if not hidden:
        result["linear_weights"] = dict(zip(NAMES, net.net.weight[0].tolist()))
    torch.save(net.state_dict(), args.output / "reranker.pt")
    with (args.output / "test-selected.jsonl").open("w") as handle:
        for clip, words in zip(test, picks):
            handle.write(json.dumps({"clip_id": clip["clip_id"], "reference": " ".join(clip["reference"]),
                                     "text": " ".join(words)}) + "\n")
    if args.dump:
        with (args.output / "lists.jsonl").open("w") as handle:
            for fold, held in enumerate(folds):
                held_set = set(held)
                fold_net = train([c for i, c in enumerate(seamless) if i not in held_set], int(hidden), l2)
                for i in held:
                    handle.write(top_list(seamless[i], fold_net, args.dump, f"seamless{fold}") + "\n")
            for clip in test:
                handle.write(top_list(clip, net, args.dump, "test") + "\n")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
