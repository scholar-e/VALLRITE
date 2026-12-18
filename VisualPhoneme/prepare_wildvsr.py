"""WildVSR (Djilali et al. 2023; 2,854 clips, 4.8 h, author-made 96x96 25 fps mouth crops) -> this repository's
npy-mouth format and a manifest. Used to check the Auto-AVSR port on crops made by people who reproduce the
published numbers (they report 38.6% for the 3,448 h Auto-AVSR model), since LRS3 test crops here are third-party.
The archive is untrusted input: only the mp4 frames and labels.json strings are read.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/wildvsr/download/WildVSR"))
    parser.add_argument("--output", type=Path, default=Path("datasets/wildvsr"))
    args = parser.parse_args()
    labels = json.loads((args.source / "labels.json").read_text())
    (args.output / "crops").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, transcript in sorted(labels.items()):
        capture, frames = cv2.VideoCapture(str(args.source / "videos" / Path(name).name)), []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        video = np.stack(frames)
        assert video.shape[1:] == (96, 96) and round(capture.get(cv2.CAP_PROP_FPS)) == 25, name
        np.save(args.output / "crops" / f"{Path(name).stem}.npy", video)
        rows.append({"clip_id": f"wildvsr:{Path(name).stem}", "dataset": "WildVSR", "split": "test",
                     "source_type": "npy-mouth", "video": f"crops/{Path(name).stem}.npy", "frames": len(video),
                     "fps": 25, "transcript": str(transcript).lower()})
    (args.output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{len(rows)} clips, {sum(r['frames'] for r in rows) / 25 / 3600:.2f} hours")


if __name__ == "__main__":
    main()
