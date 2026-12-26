import cv2, numpy as np, torch
from core.half_klt import HalfKLTMatcher
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
from pathlib import Path


def tiles(shape, core=768, halo=128):
    """Nonoverlapping native output cores with contextual input halos."""
    if core < 1 or halo < 0:
        raise ValueError("Invalid core/halo")
    h, w = shape
    for y in range(0, h, core):
        for x in range(0, w, core):
            y2, x2 = min(h, y + core), min(w, x + core)
            yield (y, y2, x, x2), (
                max(0, y - halo),
                min(h, y2 + halo),
                max(0, x - halo),
                min(w, x2 + halo),
            )


def native_decision(logits, shape, confidence=0.6, allowed=(6, 11)):
    """Argmax/confidence after interpolating logits, not a resized binary mask."""
    import torch
    from torch.nn import functional as F

    full = F.interpolate(
        logits[None].float(), size=shape, mode="bilinear", align_corners=False
    )[0]
    score, label = full.softmax(0).max(0)
    keep = torch.zeros_like(label, dtype=torch.bool)
    for value in allowed:
        keep |= label == value
    return (
        (keep & (score >= confidence)).cpu().numpy().astype(np.uint8) * 255,
        label.cpu().numpy().astype(np.uint8),
    )


def segment(frames, model_dir, output, batch_size=8):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("Segmentation requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        SegformerForSemanticSegmentation.from_pretrained(
            model_dir, local_files_only=True
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    processor = SegformerImageProcessor.from_pretrained(
        model_dir, local_files_only=True
    )
    allowed = tuple(
        int(k) for k, v in model.config.id2label.items() if v in ("road", "sidewalk")
    )
    if set(allowed) != {6, 11}:
        raise ValueError("Unexpected semantic label mapping")
    for number, row in enumerate(frames.itertuples(), 1):
        image = cv2.imread(str(row.image_path))
        if image is None or image.shape[:2] != (row.image_height, row.image_width):
            raise ValueError("Missing or wrong-size original image")
        if sha(row.image_path) != row.image_sha256:
            raise ValueError("Original image SHA mismatch")
        mask = np.zeros(image.shape[:2], np.uint8)
        label_image = np.zeros_like(mask)
        areas = list(tiles(image.shape[:2]))
        for begin in range(0, len(areas), batch_size):
            batch = areas[begin : begin + batch_size]
            crops = [
                cv2.cvtColor(image[a:b, c:d], cv2.COLOR_BGR2RGB)
                for _, (a, b, c, d) in batch
            ]
            tensor = processor(images=crops, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                logits = model(**tensor).logits
                for j, ((y, y2, x, x2), (a, b, c, d)) in enumerate(batch):
                    selected, labels = native_decision(
                        logits[j], (b - a, d - c), allowed=allowed
                    )
                    mask[y:y2, x:x2] = selected[y - a : y2 - a, x - c : x2 - c]
        if not cv2.imwrite(str(output / (row.frame_id + ".png")), mask):
            raise IOError(row.frame_id)
        print("mask", row.frame_id, flush=True)


from utils import sha, savez, seal


def generate(table, view, weights, out):
    out.mkdir()
    cv2.setNumThreads(2)
    segment(table, weights, out)
    torch.cuda.empty_cache()
    matcher = HalfKLTMatcher(view != "nadir")
    for _, group in table.groupby("run_id"):
        rows = list(group.itertuples())
        for a, b in zip(rows, rows[1:]):
            matcher.mask0, matcher.mask1 = [
                cv2.imread(str(out / (r.frame_id + ".png")), 0) for r in (a, b)
            ]
            reason = ""
            try:
                matcher(cv2.imread(a.image_path), cv2.imread(b.image_path))
            except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
                reason = str(error)
            x, y = (
                matcher.last_points[:2]
                if matcher.last_points is not None
                else (np.empty((0, 2)),) * 2
            )
            print(a.frame_id, b.frame_id, len(x), reason, flush=True)
            savez(
                out / (a.frame_id + ".npz"), reference_xy=x, target_xy=y, reason=reason
            )
    for r in table.itertuples():
        if sha(r.image_path) != r.image_sha256:
            raise ValueError("Image changed")
    seal(out, "frontend.commit.json")
