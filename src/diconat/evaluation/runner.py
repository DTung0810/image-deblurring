"""Immutable-checkpoint inference, per-image scoring and evaluation artifacts."""

import io
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from diconat.data.dataset import PairedDataset
from diconat.data.transforms import inference_pad
from diconat.evaluation.metrics import NAMES, encode_score, score_image
from diconat.io import (
    atomic_bytes,
    digest,
    file_hash,
    unique_id,
    utc_now,
    write_csv,
    write_json,
)


@torch.inference_mode()
def restore_native(model, image):
    height, width = image.shape[-2:]
    result = model(inference_pad(image))[..., :height, :width]
    if not torch.isfinite(result).all().item():
        raise FloatingPointError("Model output contains NaN or Inf")
    return result


def _preview(tensor, box=None):
    rgb = tensor[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    if box is not None:
        top, left, height, width = box
        rgb = rgb[top : top + height, left : left + width]
    return np.floor(rgb * 255 + 0.5).astype(np.uint8)


def _png(path, rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, "PNG")
    atomic_bytes(path, stream.getvalue())


def _qualitative(directory, index, sample_id, images):
    height, width = images[0].shape[-2:]
    crop_h, crop_w = min(160, height), min(160, width)
    box = ((height - crop_h) // 2, (width - crop_w) // 2, crop_h, crop_w)
    qualitative = directory / "qualitative"
    stem = f"{index:04d}"
    _png(qualitative / "restored_preview" / f"{stem}.png", _preview(images[-1]))
    panel = np.concatenate([_preview(image, box) for image in images], axis=1)
    _png(qualitative / "panels" / f"{stem}.png", panel)
    return {
        "sample_id": sample_id,
        "box_top_left_height_width": box,
        "panel": f"{stem}.png",
    }


def _means(rows):
    measures = {}
    for metric in NAMES:
        values = [row[metric] for row in rows]
        mean = (
            None
            if not values or None in values
            else (math.inf if math.inf in values else math.fsum(values) / len(values))
        )
        measures[metric] = encode_score(
            mean, "undefined_image_metric" if mean is None else None
        )
    return measures


@torch.inference_mode()
def evaluate(
    model,
    root,
    records,
    destination,
    dataset_name,
    checkpoint,
    protocol,
    manifest_hash,
    device,
    *,
    purpose,
    execution_fingerprint=None,
    should_stop=None,
):
    target = Path(destination) / "evaluations" / dataset_name / unique_id()
    target.mkdir(parents=True)
    started = time.monotonic()
    model_mode = model.training
    model.eval()
    rows, rois = [], []
    error = None
    try:
        dataset = PairedDataset(root, records)
        for index, record in enumerate(records):
            if should_stop is not None and should_stop():
                break
            blur, sharp, sample_id = dataset[index]
            blur, sharp = blur.unsqueeze(0), sharp.unsqueeze(0).clamp(0, 1)
            try:
                restored = restore_native(model, blur.to(device)).cpu().clamp(0, 1)
            except FloatingPointError as cause:
                raise FloatingPointError(f"{sample_id}: {cause}") from cause
            scores, reasons = score_image(restored, sharp)
            rows.append(
                {
                    "sample_id": sample_id,
                    "subset": record.get("subset"),
                    **scores,
                    **{f"{key}_status": reason for key, reason in reasons.items()},
                }
            )
            if index < 3 and purpose != "benchmark":
                rois.append(
                    _qualitative(target, index, sample_id, (blur, sharp, restored))
                )
    except Exception as cause:
        error = cause
    finally:
        model.train(model_mode)
    all_processed = len(rows) == len(records) and error is None
    benchmark_valid = all_processed and all(
        row[key] is not None for row in rows for key in NAMES
    )
    status = (
        ("completed_valid" if benchmark_valid else "completed_invalid")
        if all_processed
        else "partial"
    )
    summary = {
        "evaluation_id": target.name,
        "dataset": dataset_name,
        "purpose": purpose,
        "status": status,
        "all_images_processed": all_processed,
        "benchmark_valid": benchmark_valid,
        "num_images": len(rows),
        "expected_images": len(records),
        "means": _means(rows),
        "evaluation_seconds": time.monotonic() - started,
        "error": str(error) if error else None,
        "diagnostic_reason": "undefined_image_metric"
        if status == "completed_invalid"
        else None,
    }
    if all_processed:
        subsets = sorted({row["subset"] for row in rows if row["subset"] is not None})
        summary["subsets"] = {}
        for subset in subsets:
            members = [row for row in rows if row["subset"] == subset]
            summary["subsets"][subset] = {
                "count": len(members),
                "means": _means(members),
            }
    write_csv(
        target / "per_image.csv",
        rows,
        [
            "sample_id",
            "subset",
            *NAMES,
            *(f"{metric}_status" for metric in NAMES),
        ],
    )
    write_json(target / "summary.json", summary)
    write_json(
        target / "evaluation.json",
        summary
        | {
            "checkpoint": checkpoint,
            "protocol": protocol,
            "protocol_hash": digest(protocol),
            "dataset_hash": manifest_hash,
            "execution_fingerprint": execution_fingerprint,
            "per_image_sha256": file_hash(target / "per_image.csv"),
            "created_at_utc": utc_now(),
        },
    )
    if rois:
        write_json(
            target / "qualitative" / "roi_manifest.json",
            {
                "selection": "first_three_in_canonical_manifest_center_crop",
                "panel_order": ["blur", "reference", "restored"],
                "preview_quantization": "round_half_up_uint8",
                "samples": rois,
            },
        )
    if error:
        raise error
    return target, summary
