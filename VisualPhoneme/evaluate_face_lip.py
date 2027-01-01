"""Greedy phone error rate (PER) of train_face_lip checkpoints on clips their encoders never saw, next to the phone head on Auto-AVSR.

The dev talks of train_face_lip are in BRAVEn's pretraining (video with its audio) and in Auto-AVSR's training, so both
look better there than on new video. ``--set seamless``: aligned faces of Seamless Interaction (prepare_seamless
--aligned-faces; automatic transcripts, conversation). ``--set lrs3-test``: mouth crops only, put where the mouth sits in
an aligned face, so only for ``--view mouth`` models. 95% CIs resample recording sessions (Seamless) or clips (LRS3 test).
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from VisualPhoneme import train_face_lip
from VisualPhoneme.data import PHONEMES, ctc_prefix_beam_search
from VisualPhoneme.finetune_autoavsr_encoder import load_autoavsr_ctc
from VisualPhoneme.train_autoavsr_phone_head import build_head
from VisualPhoneme.train_face_lip import MOUTH, VIEWS, Clips, FaceLipPhones, PretrainedPhones, batches, collate, evaluate

SEAMLESS = Path("datasets/seamless-interaction/prepared/batch0001-faces")
ENCODER, AUTOAVSR = (Path("checkpoints/pretrained") / p for p in ("braven-large-selfsup/model.pth", "autoavsr/LRS3_V_WER19.1/model.pth"))
HEAD = Path("checkpoints/autoavsr-phone-C-pretrainall-20261207/best.pt")


class AutoAvsrPhones(torch.nn.Module):
    def __init__(self, head: Path = HEAD):
        super().__init__()
        saved = torch.load(head, map_location="cpu", weights_only=True)
        self.encoder = load_autoavsr_ctc(AUTOAVSR).encoder
        self.head = build_head({k: saved["config"].get(k) for k in ("upsample", "dropout", "context_layers", "hidden", "input_dropout")},
                               self.encoder.width)
        self.head.load_state_dict(saved["head"])
        self.outputs = self.head.upsample

    def forward(self, video, lengths, shown):
        return self.head(self.encoder(video[:, -1][MOUTH], lengths).float(), lengths).float()


class MouthClips(Clips):
    """96x96 mouth crops at their place in a 144x144 aligned face."""

    def __getitem__(self, index):
        row = self.rows[index]
        mouth = np.load(self.root / row["crops"])
        face = np.zeros((1, len(mouth), 144, 144), np.uint8)
        face[0, :, 46:142, 24:120] = mouth
        return self.item(face, row, index)


def load(run: str, view: str):
    if "autoavsr" in (run, view):
        return AutoAvsrPhones(HEAD if run == "autoavsr" else Path(run)).cuda()
    state = torch.load(Path(run) / "last.pt", map_location="cpu", weights_only=True)["model"]
    outputs = len(state["phones.bias"]) // 40
    if "encoder.after_norm.weight" in state:
        model = PretrainedPhones(ENCODER, view, Path("checkpoints/face-alone-20261226/last.pt"), outputs)
    else:
        model = FaceLipPhones(view=view, outputs=outputs, timing="timing.weight" in state)
    model.load_state_dict(state)
    return model.cuda()


def beam(path: np.ndarray) -> list[dict]:
    torch.set_num_threads(1)
    found = ctc_prefix_beam_search(torch.from_numpy(path).double(), beam_width=64, top_n=5, token_top_k=12)
    return [{"rank": rank, "phones": [PHONEMES[i - 1] for i in ids], "ctc_log_score": score} for rank, (ids, score) in enumerate(found, 1)]


@torch.inference_mode()
def save_paths(model, rows: list[dict], root: Path, view: str, output: Path) -> None:
    """The five best phone paths of every clip, as the 9B decoder reads them (evaluate_llama_visual)."""
    model.eval()
    paths, shown = [None] * len(rows), torch.tensor(VIEWS.get(view, VIEWS["mouth"]), device="cuda").bool()
    for video, lengths, _, _, indices, _ in torch.utils.data.DataLoader(
            Clips(rows, root, False), batch_sampler=batches(rows, 1600, None), collate_fn=collate, num_workers=2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(video.cuda(), lengths.cuda(), shown.expand(len(video), 2)).cpu().numpy()
        for slot, i in enumerate(indices):
            paths[i] = out[slot, :int(lengths[slot]) * model.outputs]
    output.parent.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(8) as pool, output.open("w") as handle:
        for row, found in zip(rows, pool.imap(beam, paths, chunksize=16)):
            handle.write(json.dumps({"clip_id": row["clip_id"], "reference_phones": row["phonemes"],
                                     "reference_words": row["transcript"].split(), "phone_hypotheses": found}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="VIEW=CHECKPOINT_FOLDER, autoavsr or autoavsr=HEAD_FILE; differences are against the first")
    parser.add_argument("--set", choices=("seamless", "lrs3-test"), default="seamless")
    parser.add_argument("--index", type=Path, help="read the clips of this index.jsonl (full crop paths) instead of --set")
    parser.add_argument("--clips", type=int, help="only the first N clips")
    parser.add_argument("--output", type=Path, help="keep the edits of every clip")
    parser.add_argument("--paths", type=Path, help="only save the five best phone paths of the one run given, to this file")
    args = parser.parse_args()
    if args.index:
        root, rows = args.index.parent, [json.loads(line) for line in args.index.open()]
    elif args.set == "seamless":
        root = SEAMLESS
        rows = [r | {"crops": f"{path.parent.name}/{r['crops']}"} for path in sorted(root.glob("0*/index.jsonl"))
                for r in map(json.loads, path.open())]
    else:
        assert not any(r.startswith(("both=", "face=")) for r in args.runs), "no faces in this set"
        root = Path("datasets/lrs3")
        rows = [r | {"crops": r["video"], "talk": r["clip_id"]} for r in map(json.loads, (root / "manifests/test.jsonl").open())]
        train_face_lip.Clips = MouthClips
    rows = rows[:args.clips]
    if args.paths:
        (run,), (view, _, folder) = args.runs, args.runs[0].rpartition("=")
        return save_paths(load(folder, view or "mouth"), rows, root, view or "mouth", args.paths)
    phones = np.array([len(r["phonemes"]) for r in rows])
    group = np.unique([r["talk"] for r in rows], return_inverse=True)[1]
    rng = np.random.default_rng(0)
    weights = [np.bincount(rng.integers(0, group.max() + 1, group.max() + 1), minlength=group.max() + 1)[group] for _ in range(2000)]
    rate = lambda edits, w=1: 100 * (edits * w).sum() / (phones * w).sum()
    show = lambda edits: "%.2f%% (%.2f to %.2f)" % (rate(edits), *np.percentile([rate(edits, w) for w in weights], [2.5, 97.5]))
    print(f"{args.index or args.set}: {len(rows)} clips, {group.max() + 1} groups, {phones.sum()} phones", flush=True)
    first, kept = None, {}
    for run in args.runs:
        view, _, folder = run.rpartition("=")
        name = view or "mouth"
        edits = np.array(evaluate(load(folder, name), rows, root, 1600, {name: VIEWS.get(name, VIEWS["mouth"])})[name])
        print(f"{run}: PER {show(edits)}" + ("" if first is None else f"; minus the first {show(edits - first)}"), flush=True)
        first, kept[run] = edits if first is None else first, edits.tolist()
    if args.output:
        args.output.write_text(json.dumps({"clip_ids": [r["clip_id"] for r in rows], "phones": phones.tolist(), "edits": kept}))


if __name__ == "__main__":
    main()
