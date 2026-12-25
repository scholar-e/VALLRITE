"""Put misplaced frames of the third-party LRS3 test crops back where the standard crop has them (no labels read).

The 96x96 test crops sometimes jump to a cheek or lose the mouth. The landmark archive holds the original-frame
landmarks of the same 1,321 clips under their video names, so the standard crop of every frame is known; only the
relation between the third-party crop and the original frame is missing. Three steps:
1. match: which landmark file belongs to which crop. The crops keep the archive's folder order (whole videos, clips
   shuffled inside), so the videos must tile the list with equal clip lengths; among the tilings an exact solver takes
   the one whose mouth and nose shapes agree best over time.
2. FAN finds the mouth and nose inside each crop; a similarity fit of the matched landmarks to them maps the original
   frame to the crop, hence the crop to its standard place.
3. Frames that are off by more than --gate pixels are shifted there. Smaller offsets are within FAN's error on such
   crops (2-3 px): correcting those too made validation clips worse, and so did filling lost pixels from neighbours.

Gate and method were chosen on LRS3 validation clips with synthetic damage. Clips without a certain match stay as
they are. Writes the changed crops and a manifest of the changed clips only.
"""
import argparse
import collections
import json
import logging
from pathlib import Path

import cv2
from face_alignment.utils import crop, get_preds_fromhm
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import lil_matrix
import torch

from VisualPhoneme.autoavsr_crops import MEAN_FACE, STABLE_POINTS, interpolate_landmarks, load_raw_landmarks
from VisualPhoneme.fan_landmarks import load_model

LOGGER = logging.getLogger(__name__)
REFERENCE = np.load(MEAN_FACE)
BIAS = np.load(MEAN_FACE.parent / "fan_mouth_crop_bias.npy")  # FAN's mean error on correct crops (160 validation clips)
POINTS = [*range(30, 36), *range(48, 68)]  # nose and mouth
CORNERS = np.array([[24.0, 24], [72, 24], [72, 72], [24, 72]])


def apply(transforms: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transforms[..., :2].swapaxes(-1, -2) + transforms[..., None, :, 2]


def standard(landmarks: np.ndarray) -> np.ndarray:
    """[time, 2, 3] original frame -> 96x96 crop, as autoavsr_crops.crop_mouths."""
    stable, out = list(STABLE_POINTS), []
    for i in range(len(landmarks)):
        margin = min(6, i, len(landmarks) - 1 - i)
        smooth = landmarks[i - margin:i + margin + 1].mean(0)
        smooth = smooth + landmarks[i].mean(0) - smooth.mean(0)
        a = cv2.estimateAffinePartial2D(smooth[stable], REFERENCE[stable], method=cv2.LMEDS)[0]
        a[:, 2] -= np.round(np.clip((smooth[48:68] @ a[:, :2].T + a[:, 2]).mean(0) - 48, 0, 256))
        out.append(a)
    return np.stack(out)


def similarity(source: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted least-squares similarity per frame; points [time, n, 2], weights [time, n] -> [time, 2, 3]."""
    w = weights / weights.sum(1, keepdims=True)
    p0, q0 = (w[..., None] * source).sum(1), (w[..., None] * target).sum(1)
    p, q = source - p0[:, None], target - q0[:, None]
    d = (w * (p ** 2).sum(-1)).sum(1)
    a, b = (w * (p * q).sum(-1)).sum(1) / d, (w * (p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0])).sum(1) / d
    m = np.stack([np.stack([a, -b], -1), np.stack([b, a], -1)], 1)
    return np.concatenate([m, (q0 - (m @ p0[..., None])[..., 0])[..., None]], 2)


@torch.no_grad()
def mouth_points(model, frames: np.ndarray, zoom: float = 1.2) -> np.ndarray:
    """FAN's 68 points in crop pixels: the crop is put at its place on the mean face, which gives the face box."""
    low, high = REFERENCE.min(0), REFERENCE.max(0)
    offset = np.round(REFERENCE[48:68].mean(0) - 48)
    x, y = offset.astype(int)
    center, scale, inputs, out = (low + high) / 2, (high - low).sum() * zoom / 195, [], []
    for frame in frames:
        canvas = cv2.copyMakeBorder(frame, y, 160 - y, x, 160 - x, cv2.BORDER_REPLICATE)
        inputs.append(crop(np.repeat(canvas[..., None], 3, 2), center.copy(), scale))
    batch = torch.from_numpy(np.stack(inputs).transpose(0, 3, 1, 2)).float() / 255
    for part in batch.split(128):
        heat = model.face_alignment_net(part.cuda())
        heat = (heat[-1] if isinstance(heat, list) else heat).float().cpu().numpy()
        out += [get_preds_fromhm(h[None], center.copy(), scale)[1].reshape(68, 2) - offset for h in heat]
    return np.stack(out)


def shape(points: np.ndarray) -> np.ndarray:
    p = points[:, POINTS] - points[:, POINTS].mean(1, keepdims=True)
    p = p / np.sqrt((p ** 2).sum((-1, -2), keepdims=True))
    return p[..., 0] + 1j * p[..., 1]


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over frames of the shape difference left after the best rotation, 0 to 1."""
    return float(np.mean(1 - np.abs((a.conj() * b).sum(-1)) ** 2))


def match(found: list[np.ndarray], files: dict[str, np.ndarray]) -> list[tuple[str, bool]]:
    """Per crop: its landmark file ("VIDEO/CLIP.pkl") and whether the match is certain."""
    lengths, shapes = [len(p) for p in found], [shape(p) for p in found]
    videos = collections.defaultdict(list)
    for name, landmarks in files.items():
        videos[name.split("/")[0]].append((name, len(landmarks), shape(landmarks)))
    options = []  # (start, cost, video, files in crop order)
    for start in range(len(found)):
        for video, clips in videos.items():
            stop = start + len(clips)
            if sorted(lengths[start:stop]) != sorted(c[1] for c in clips):
                continue
            cost = np.array([[distance(shapes[i], c[2]) if lengths[i] == c[1] else 9.0 for c in clips]
                             for i in range(start, stop)])
            rows, columns = linear_sum_assignment(cost)
            options.append((start, float(cost[rows, columns].sum()), video, [clips[j][0] for j in columns]))
    index = {video: len(found) + i for i, video in enumerate(videos)}
    cover = lil_matrix((len(found) + len(videos), len(options)))  # every crop once, every video once
    for j, (start, _, video, names) in enumerate(options):
        cover[list(range(start, start + len(names))) + [index[video]], j] = 1
    solution = milp([o[1] for o in options], constraints=LinearConstraint(cover.tocsr(), 1, 1), bounds=Bounds(0, 1),
                    integrality=np.ones(len(options)), options={"mip_rel_gap": 0})
    assert solution.success, solution.message
    result = [("", False)] * len(found)
    for j in np.flatnonzero(np.round(solution.x)):
        start, _, video, names = options[j]
        alone = sum(o[0] == start and len(o[3]) == len(names) for o in options) == 1
        for i, name in enumerate(names, start):
            rivals = [distance(shapes[i], c[2]) for v in videos.values() for c in v
                      if c[1] == lengths[i] and c[0] != name and (not alone or v is videos[video])]
            result[i] = name, distance(shapes[i], shape(files[name])) < 0.8 * min(rivals, default=9.0)
    return result


def realign(frames: np.ndarray, found: np.ndarray, landmarks: np.ndarray, gate: float) -> tuple[np.ndarray, int]:
    """The clip with its misplaced frames shifted, and how many were."""
    target, weights = standard(landmarks), np.ones((len(frames), len(POINTS)))
    for _ in range(4):  # robust fit
        fit = similarity(landmarks[:, POINTS], found[:, POINTS], weights)
        error = np.linalg.norm(apply(fit, landmarks[:, POINTS]) - found[:, POINTS], axis=-1)
        weights = 1 / np.maximum(error, 1.0)
    inverse = np.linalg.inv(fit[:, :, :2])
    original = (CORNERS - fit[:, None, :, 2]) @ inverse.swapaxes(-1, -2)
    move = (apply(target, original) - CORNERS).mean(1)
    zoom = np.hypot(fit[:, 0, 0], fit[:, 1, 0]) / np.hypot(target[:, 0, 0], target[:, 1, 0])
    mouth = apply(fit, landmarks[:, 48:68]).mean(1)
    good = (np.median(error, 1) < 4) & (zoom > 0.7) & (zoom < 1.4) & (mouth > 4).all(1) & (mouth < 92).all(1)
    if good.mean() < 0.3:
        return frames, 0
    time = np.arange(len(frames))
    move = np.stack([np.interp(time, time[good], m[good]) for m in move.T], 1)
    out, moved = frames.copy(), np.linalg.norm(move, axis=1) > gate
    for i in np.flatnonzero(moved):
        out[i] = cv2.warpAffine(frames[i], np.float32([[1, 0, move[i, 0]], [0, 1, move[i, 1]]]), (96, 96),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, int(moved.sum())


def self_check() -> None:
    rng, time = np.random.default_rng(0), np.arange(30)[:, None, None]
    faces = {f"{v}/{k}.pkl": REFERENCE / 2 + 60 + 4 * np.sin(time / 3 + rng.uniform(0, 6, (1, 68, 2)))
             for v in "abc" for k in range(2)}
    order = ["b/1.pkl", "b/0.pkl", "a/0.pkl", "a/1.pkl", "c/1.pkl", "c/0.pkl"]
    found = [apply(standard(faces[n]), faces[n]) for n in order]
    assert match(found, faces) == [(n, True) for n in order]
    clip = np.repeat(cv2.GaussianBlur(rng.integers(0, 255, (96, 96), np.uint8), (0, 0), 3)[None], 30, 0)
    assert realign(clip, found[0], faces[order[0]], 6)[1] == 0, "a correct crop must stay as it is"
    points, broken = found[0].copy(), clip.copy()
    points[10:14, :, 0] += 20
    broken[10:14] = np.roll(clip[10:14], 20, 2)
    fixed, count = realign(broken, points, faces[order[0]], 6)
    assert count == 4 and np.abs(fixed[12, 30:66, 30:66].astype(int) - clip[12, 30:66, 30:66]).mean() < 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/lrs3/manifests/test.jsonl"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets/lrs3"))
    parser.add_argument("--landmarks", type=Path, default=Path("datasets/lrs3/LRS3_landmarks/test"))
    parser.add_argument("--gate", type=float, default=6.0, help="shift frames that are off by more than this (pixels)")
    parser.add_argument("--output", required=True, help="directory name under --data-root for the changed crops")
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(filename)s:%(lineno)d %(message)s", force=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in args.manifest.open()]
    clips = [np.load(args.data_root / row["video"], allow_pickle=False) for row in rows]
    files = {str(p.relative_to(args.landmarks)): interpolate_landmarks(load_raw_landmarks(p))
             for p in sorted(args.landmarks.glob("*/*.pkl"))}
    model = load_model()
    found = [mouth_points(model, clip) for clip in clips]
    matches = match(found, files)
    LOGGER.info("%d of %d matches certain", sum(sure for _, sure in matches), len(rows))
    (args.data_root / args.output).mkdir(parents=True, exist_ok=True)
    frames = 0
    with args.output_manifest.open("w") as out:
        for row, clip, points, (name, sure) in zip(rows, clips, found, matches):
            fixed, count = realign(clip, points - BIAS, files[name], args.gate) if sure else (clip, 0)
            if count:
                frames += count
                video = f"{args.output}/{Path(row['video']).name}"
                np.save(args.data_root / video, fixed)
                out.write(json.dumps(row | {"video": video, "realigned_frames": count, "landmark_file": name}) + "\n")
    LOGGER.info("shifted %d of %d frames, in %d clips", frames, sum(map(len, clips)),
                sum(1 for _ in args.output_manifest.open()))


if __name__ == "__main__":
    main()
