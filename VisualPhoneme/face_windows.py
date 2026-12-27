"""Aligned-face windows for LRS3 clips without supplied landmarks (pretrain), so that training can crop from the videos.

For each manifest row (frames ``frame_start``:``frame_end`` of a video) FAN landmarks on every 2nd frame, interpolated,
give one 2x3 transform per frame from the video to the 144x144 aligned face of ``face_lip_crops.py --aligned-faces``.
About 24 bytes per frame instead of 21 kB for the crop. Clips of talks in ``--exclude-talks`` (our dev talks) are left out.

OUTPUT/shard-NNNNN.npz: ``ids``, ``ends`` (cumulative frames) and ``transforms`` of the clips that worked. Resumable by shard.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import logging
from multiprocessing import get_context
from pathlib import Path
import time

import cv2
import numpy as np

from VisualPhoneme.autoavsr_crops import MEAN_FACE, mouth_windows
from VisualPhoneme.face_lip_crops import FACE_MARGINS

LOGGER = logging.getLogger(__name__)
FACE, EVERY, DETECT_EVERY, SHARD = 144, 2, 25, 256


def key_frames(count: int, every: int) -> np.ndarray:
    return np.unique([*range(0, count, every), count - 1])


def read_frames(path: Path, start: int, count: int, wanted=None, color: int = cv2.COLOR_BGR2GRAY) -> list[np.ndarray]:
    """Frames start:start+count, or only the ``wanted`` offsets among them."""
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    wanted, frames = None if wanted is None else set(wanted.tolist()), []
    for offset in range(count):
        if not capture.grab():
            break
        if wanted is None or offset in wanted:
            frames.append(cv2.cvtColor(capture.retrieve()[1], color))
    capture.release()
    return frames


def crop_faces(frames: list[np.ndarray], transforms: np.ndarray) -> np.ndarray:
    return np.stack([cv2.warpAffine(f, t, (FACE, FACE), flags=cv2.INTER_LINEAR) for f, t in zip(frames, transforms)])


def face_transforms(landmarks: np.ndarray, reference: np.ndarray) -> np.ndarray:
    above, _, before, _ = FACE_MARGINS
    return np.stack([np.float32(t - [[0, 0, left - before], [0, 0, top - above]])
                     for t, top, left in mouth_windows(landmarks, reference)])


def write_shard(path: Path, ids: list[str], counts: list[int], points: list[np.ndarray | None]) -> tuple[int, int]:
    cv2.setNumThreads(1)
    reference, kept, transforms = np.load(MEAN_FACE), [], []
    for clip_id, count, keys in zip(ids, counts, points):
        if keys is None:
            continue
        times, flat = key_frames(count, EVERY), keys.reshape(len(keys), -1)
        dense = np.stack([np.interp(np.arange(count), times, flat[:, k]) for k in range(136)], 1).reshape(count, 68, 2)
        try:
            transforms.append(face_transforms(dense, reference))
            kept.append(clip_id)
        except (ValueError, cv2.error):
            continue
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, ids=np.array(kept), ends=np.cumsum([len(t) for t in transforms]),
             transforms=np.concatenate(transforms))
    temporary.rename(path)
    return len(kept), sum(len(t) for t in transforms)


def detect(net, frames: np.ndarray) -> np.ndarray:
    """RGB [n, H, W, 3] -> [n, 4] box of the largest face (its best-scoring candidate), nan where none scores over 0.5."""
    import torch
    out = []
    for part in np.split(frames, range(128, len(frames), 128)):
        x = torch.from_numpy(part).cuda().permute(0, 3, 1, 2).float().flip(1)
        maps = net(x - torch.tensor([104.0, 117.0, 123.0], device="cuda").view(1, 3, 1, 1))
        scores, boxes = [], []
        for level in range(len(maps) // 2):
            stride, score, loc = 2 ** (level + 2), maps[2 * level].float().softmax(1)[:, 1], maps[2 * level + 1].float()
            y, x_ = torch.meshgrid(*(torch.arange(n, device="cuda") * stride + stride / 2 for n in score.shape[1:]), indexing="ij")
            size = 4 * stride * torch.exp(0.2 * loc[:, 2:])
            corner = torch.stack([x_, y])[None] + 0.1 * 4 * stride * loc[:, :2] - size / 2
            scores.append(score.flatten(1))
            boxes.append(torch.cat([corner, corner + size], 1).flatten(2).transpose(1, 2))
        score, box = torch.cat(scores, 1), torch.cat(boxes, 1)
        good = score > 0.5
        area = (box[..., 2] - box[..., 0]) * (box[..., 3] - box[..., 1])
        pick = (area * good).argmax(1)
        largest = box[torch.arange(len(box)), pick][:, None]
        overlap = (torch.minimum(box[..., 2:], largest[..., 2:]) - torch.maximum(box[..., :2], largest[..., :2])).clamp(min=0).prod(-1)
        same = overlap / (area + area.gather(1, pick[:, None]) - overlap) > 0.3
        best = box[torch.arange(len(box)), (score * (same & good)).argmax(1)]
        out.append(torch.where(good.any(1, keepdim=True), best, torch.nan).cpu().numpy())
    return np.concatenate(out)


def landmarks(net, frames: list[np.ndarray], centers: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """FAN on RGB frames -> [n, 68, 2] with sub-pixel precision (face_alignment truncates to whole pixels)."""
    import torch
    from face_alignment.utils import crop
    out = []
    for start in range(0, len(frames), 256):
        part = slice(start, start + 256)
        crops = np.stack([crop(f, c, s) for f, c, s in zip(frames[part], centers[part], scales[part])])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heat = net(torch.from_numpy(crops).cuda().permute(0, 3, 1, 2).float() / 255)
        heat = (heat[-1] if isinstance(heat, (list, tuple)) else heat).float()
        size, index = heat.shape[-1], heat.flatten(2).argmax(-1)
        x, y = index % size, index // size
        at = lambda dx, dy: heat.flatten(2).gather(2, ((y + dy).clamp(0, size - 1) * size + (x + dx).clamp(0, size - 1))[..., None])[..., 0]
        inside = (x > 0) & (x < size - 1) & (y > 0) & (y < size - 1)
        points = torch.stack([x + 0.5 + 0.25 * inside * (at(1, 0) - at(-1, 0)).sign(),
                              y + 0.5 + 0.25 * inside * (at(0, 1) - at(0, -1)).sign()], -1).cpu().numpy()
        height = 200 * scales[part][:, None, None]
        out.append((points / size - 0.5) * height + centers[part][:, None])
    return np.concatenate(out)


def shard_points(model, clips: list[list[np.ndarray]], counts: list[int]) -> list[np.ndarray | None]:
    """Landmarks of every key frame of every clip; None where frames are missing or no face was found."""
    from face_alignment.api import CENTER_Y_OFFSET
    keys = [key_frames(n, EVERY) for n in counts]
    probe = [np.unique(np.searchsorted(k, key_frames(n, DETECT_EVERY))) for k, n in zip(keys, counts)]
    fine = [i for i, (c, k) in enumerate(zip(clips, keys)) if len(c) == len(k) and all(f.shape == (224, 224, 3) for f in c)]
    boxes = detect(model.face_detector.face_detector, np.stack([clips[i][j] for i in fine for j in probe[i]]))
    centers, scales, used, at = [], [], [], 0
    for i in fine:
        found, at = boxes[at:at + len(probe[i])], at + len(probe[i])
        good = ~np.isnan(found[:, 0])
        if not good.any():
            continue
        x1, y1, x2, y2 = (np.interp(keys[i], keys[i][probe[i]][good], found[good, k]) for k in range(4))
        centers.append(np.stack([(x1 + x2) / 2, (y1 + y2) / 2 - (y2 - y1) * CENTER_Y_OFFSET], 1))
        scales.append((x2 - x1 + y2 - y1) / model.face_detector.reference_scale)
        used.append(i)
    points = landmarks(model.face_alignment_net, [f for i in used for f in clips[i]], np.concatenate(centers), np.concatenate(scales))
    result, at = [None] * len(clips), 0
    for i in used:
        result[i], at = points[at:at + len(keys[i])], at + len(keys[i])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/lrs3/manifests/fan/pretrain-segments-all.jsonl"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets/lrs3"))
    parser.add_argument("--exclude-talks", type=Path, default=Path("datasets/lrs3/aligned-face-crops/index.jsonl"),
                        help="index whose dev talks are left out")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import torch
    from VisualPhoneme.fan_landmarks import load_model
    from VisualPhoneme.thermal import ThermalGuard
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True,
                        handlers=[logging.FileHandler(args.output / "run.log"), logging.StreamHandler()])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    dev = {r["talk"] for r in map(json.loads, args.exclude_talks.open()) if r["split"] == "dev"}
    rows = [r for r in map(json.loads, args.manifest.open()) if Path(r["video"]).parent.name not in dev]
    rows = [r for r in rows if r["frames"] >= 12][:args.limit]
    shards = [(args.output / f"shard-{i // SHARD:05d}.npz", rows[i:i + SHARD]) for i in range(0, len(rows), SHARD)]
    todo = [s for s in shards if not s[0].exists()]
    LOGGER.info("%d clips outside %d dev talks, %d of %d shards to do", len(rows), len(dev), len(todo), len(shards))
    model = load_model()
    read = lambda r: read_frames(args.data_root / r["video"], r.get("frame_start", 0), r["frames"],
                                 key_frames(r["frames"], EVERY), cv2.COLOR_BGR2RGB)
    started, frames, kept, seen, writing = time.monotonic(), 0, 0, 0, []
    with ThermalGuard(args.output, True), torch.inference_mode(), ThreadPoolExecutor(6) as readers, \
            ProcessPoolExecutor(4, mp_context=get_context("spawn")) as writers:
        ahead = [[readers.submit(read, r) for r in part] for _, part in todo[:3]]
        for number, (path, part) in enumerate(todo, 1):
            clips = [f.result() for f in ahead.pop(0)]
            if number + 2 < len(todo):
                ahead.append([readers.submit(read, r) for r in todo[number + 2][1]])
            counts = [r["frames"] for r in part]
            writing.append(writers.submit(write_shard, path, [r["clip_id"] for r in part], counts, shard_points(model, clips, counts)))
            while len(writing) > 8 or (writing and number == len(todo)):
                done = writing.pop(0).result()
                kept, frames, seen = kept + done[0], frames + done[1], seen + 1
                if seen % 20 == 0 or seen == len(todo):
                    LOGGER.info("%d/%d shards, %d clips kept, %.0f frames/s", seen, len(todo), kept, frames / (time.monotonic() - started))
    LOGGER.info("done")


if __name__ == "__main__":
    main()
