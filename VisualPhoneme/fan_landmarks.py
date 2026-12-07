"""68-point landmarks for LRS3 videos that ship without them (pretrain), with FAN (``face-alignment`` 2DFAN4).

The face box comes from the package's S3FD detector on one frame per second, linearly interpolated in between
(LRS3 videos are face tracks, so the face moves slowly); FAN then runs on every frame in batches. Output matches
``autoavsr_crops.load_raw_landmarks``: one [68, 2] array per frame in iBUG order, pixel coordinates.
"""
import numpy as np
import torch
from face_alignment import FaceAlignment, LandmarksType
from face_alignment.api import CENTER_Y_OFFSET
from face_alignment.utils import crop, get_preds_fromhm


def load_model(device: str = "cuda") -> FaceAlignment:
    return FaceAlignment(LandmarksType.TWO_D, device=device, face_detector="sfd")


def face_boxes(model: FaceAlignment, frames: list[np.ndarray], every: int = 25) -> np.ndarray | None:
    """[time, 4] boxes (x1, y1, x2, y2): largest detection on every ``every``-th frame, interpolated."""
    keys, found = sorted({*range(0, len(frames), every), len(frames) - 1}), {}
    for key in keys:
        detections = model.face_detector.detect_from_image(frames[key].copy())
        if len(detections):
            found[key] = max(detections, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))[:4]
    if not found:
        return None
    times = np.array(sorted(found))
    boxes = np.array([found[t] for t in times], dtype=np.float64)
    return np.stack([np.interp(np.arange(len(frames)), times, boxes[:, k]) for k in range(4)], 1)


@torch.no_grad()
def clip_landmarks(model: FaceAlignment, frames: list[np.ndarray], batch: int = 256) -> np.ndarray | None:
    """frames: RGB uint8 [H, W, 3] -> [time, 68, 2] or None if no face was found."""
    boxes = face_boxes(model, frames)
    if boxes is None:
        return None
    centers = np.stack([boxes[:, 2] - (boxes[:, 2] - boxes[:, 0]) / 2,
                        boxes[:, 3] - (boxes[:, 3] - boxes[:, 1]) / 2 - (boxes[:, 3] - boxes[:, 1]) * CENTER_Y_OFFSET], 1)
    scales = (boxes[:, 2] - boxes[:, 0] + boxes[:, 3] - boxes[:, 1]) / model.face_detector.reference_scale
    out = []
    for start in range(0, len(frames), batch):
        crops = np.stack([crop(frames[i], centers[i], scales[i]).transpose(2, 0, 1)
                          for i in range(start, min(start + batch, len(frames)))]).astype(np.float32) / 255.0
        heatmaps = model.face_alignment_net(torch.from_numpy(crops).to(model.device))
        heatmaps = (heatmaps[-1] if isinstance(heatmaps, list) else heatmaps).float().cpu().numpy()
        for offset, heatmap in enumerate(heatmaps):
            i = start + offset
            out.append(get_preds_fromhm(heatmap[None], centers[i], scales[i])[1].reshape(68, 2))
    return np.stack(out)
