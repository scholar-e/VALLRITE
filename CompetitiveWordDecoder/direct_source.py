"""Auto-AVSR's own word hypotheses as a candidate source, without the phones -> 9B round trip.

Writes the layout seamless_reranker.py reads (OUTPUT/phones20/NAME/decodeK/ranked/scores.jsonl, 20 candidates per
clip in four files of five) plus OUTPUT/hypotheses/NAME/phone-hypotheses.jsonl (clip list, references, and the 20 phone strings in the form
train_listwise_chooser.py --evidence reads). The 20
are the best word hypothesis behind each distinct dictionary phone string, as tools/run-autoavsr-source picks them;
the path score is Auto-AVSR's beam score and the decoder score is 0 (no 9B), unless the N-best rows bring
their own "path" and "decoder" scores (multiview_merge.py).
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nbest", type=Path, nargs="+", required=True, help="export_autoavsr_word_nbest.py nbest.jsonl")
    parser.add_argument("--clips", nargs="+", required=True, metavar="NAME=FILE", help="each set's clips: a "
                        "phone-hypotheses.jsonl (reference_words) or a manifest (transcript); an empty file is allowed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    nbest = {(r := json.loads(line))["clip_id"]: r["nbest"] for path in args.nbest for line in path.open()}
    for name, path in (item.split("=") for item in args.clips):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        handles = []
        for k in range(4):
            directory = args.output / "phones20" / name / f"decode{k}" / "ranked"
            directory.mkdir(parents=True, exist_ok=True)
            handles.append((directory / "scores.jsonl").open("w"))
        (args.output / "hypotheses" / name).mkdir(parents=True, exist_ok=True)
        padded = 0
        with (args.output / "hypotheses" / name / "phone-hypotheses.jsonl").open("w") as listing:
            for row in rows:
                paths = list({tuple(h["phones"]): h for h in reversed(nbest[row["clip_id"]]) if h["phones"]}.values())
                paths.sort(key=lambda h: -h["score"])
                assert paths, row["clip_id"]
                padded += len(paths) < 20
                paths = (paths + [paths[-1]] * 20)[:20]  # repeats of the last fill a short list
                for i, h in enumerate(paths):
                    handles[i // 5].write(json.dumps({
                        "clip_id": row["clip_id"], "phone_rank": i % 5 + 1, "text": h["text"],
                        "hit_generation_cap": False, "phone_path_log_score": h.get("path", h["score"]),
                        "decoder_log_probability": h.get("decoder", 0.0)}) + "\n")
                listing.write(json.dumps({
                    "clip_id": row["clip_id"],
                    "reference_words": row.get("reference_words") or row["transcript"].split(),
                    "phone_hypotheses": [{"rank": i, "phones": h["phones"], "ctc_log_score": h["score"]}
                                         for i, h in enumerate(paths, 1)]}) + "\n")  # the chooser's --evidence
        for handle in handles:
            handle.close()
        print(f"{name}: {len(rows)} clips, {padded} padded to 20")


if __name__ == "__main__":
    main()
