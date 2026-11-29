"""Pair capture files and compare detector outputs against a phone HEIC."""

from collections import Counter
from pathlib import Path

import numpy as np


def denoise_tiled(image, denoiser, *, tileSize=512, halo=96):
    """Run the U-Net on overlapping tiles while preserving its eight-pixel phase.

    The 96-pixel halo covers this CompactUNet's receptive field. Bottom and
    right reflection padding matches full-frame inference for odd dimensions.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
        raise ValueError("Expected an H x W x 3 image with dimensions at least 2")
    if (not isinstance(tileSize, int) or not isinstance(halo, int) or tileSize < 8
            or halo < 96 or tileSize % 8 or halo % 8):
        raise ValueError("tileSize must be a positive multiple of eight and halo at least 96")
    height, width = image.shape[:2]
    padding = ((0, (-height) % 8), (0, (-width) % 8), (0, 0))
    padded = np.pad(image, padding, mode="reflect") if any(p[1] for p in padding) else image
    output = np.empty(padded.shape, dtype=np.float32)
    for top in range(0, padded.shape[0], tileSize):
        for left in range(0, padded.shape[1], tileSize):
            bottom = min(top + tileSize, padded.shape[0])
            right = min(left + tileSize, padded.shape[1])
            outerTop, outerLeft = max(top - halo, 0), max(left - halo, 0)
            outerBottom = min(bottom + halo, padded.shape[0])
            outerRight = min(right + halo, padded.shape[1])
            tile = padded[outerTop:outerBottom, outerLeft:outerRight]
            result = np.asarray(denoiser(tile))
            if result.shape != tile.shape or not np.isfinite(result).all():
                raise ValueError("Denoiser must return a finite image matching the tile shape")
            output[top:bottom, left:right] = result[
                top - outerTop:bottom - outerTop, left - outerLeft:right - outerLeft
            ]
    return output[:height, :width]


def find_capture_pairs(folder):
    """Return same-stem DNG/HEIC pairs, rejecting missing or ambiguous files."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Detection folder does not exist: {folder}")
    captures = {}
    for path in sorted(folder.iterdir()):
        extension = path.suffix.lower()
        if not path.is_file() or extension not in {".dng", ".heic"}:
            continue
        key = path.stem.casefold()
        kind = "raw" if extension == ".dng" else "heic"
        capture = captures.setdefault(key, {})
        if kind in capture:
            raise ValueError(f"Multiple {kind} files for scene {path.stem}")
        capture[kind] = path
    missing = [key for key, capture in captures.items() if set(capture) != {"raw", "heic"}]
    if missing:
        raise ValueError(f"Missing DNG or HEIC for: {', '.join(missing)}")
    return [(capture["raw"], capture["heic"]) for capture in captures.values()]


def compare_class_counts(referenceLabels, candidateLabels):
    """Compare detected classes without claiming that individual objects match."""
    reference = np.asarray(referenceLabels)
    candidate = np.asarray(candidateLabels)
    if reference.ndim != 1 or candidate.ndim != 1:
        raise ValueError("Detection labels must be one-dimensional")
    referenceCounts = Counter(reference.tolist())
    candidateCounts = Counter(candidate.tolist())
    classes = referenceCounts.keys() | candidateCounts.keys()
    commonClasses = referenceCounts.keys() & candidateCounts.keys()
    return {
        "count_difference_vs_phone": len(candidate) - len(reference),
        "class_count_difference": sum(
            abs(candidateCounts[label] - referenceCounts[label]) for label in classes
        ),
        "classes_in_both": len(commonClasses),
        "class_presence_jaccard": len(commonClasses) / len(classes) if classes else None,
    }


def compare_detections(reference, candidate, iouThreshold=0.5):
    """Greedily match same-class boxes by IoU; reference is not ground truth.

    Inputs are mappings containing NumPy arrays for boxes (N x 4), labels, and
    scores. Ratios with zero denominators are returned as None.
    """
    if not 0 <= iouThreshold <= 1:
        raise ValueError("IoU threshold must be between 0 and 1")
    for prediction in (reference, candidate):
        boxes = np.asarray(prediction["boxes"])
        labels = np.asarray(prediction["labels"])
        scores = np.asarray(prediction["scores"])
        if (boxes.ndim != 2 or boxes.shape[1] != 4 or labels.shape != (len(boxes),)
                or scores.shape != (len(boxes),)):
            raise ValueError("Expected boxes (N, 4), labels (N,), and scores (N,)")
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Detector output must be finite")
        if np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError("Boxes must have positive width and height")

    pairs = []
    for referenceIndex, referenceBox in enumerate(reference["boxes"]):
        for candidateIndex, candidateBox in enumerate(candidate["boxes"]):
            if reference["labels"][referenceIndex] != candidate["labels"][candidateIndex]:
                continue
            intersectionSize = np.maximum(
                np.minimum(referenceBox[2:], candidateBox[2:])
                - np.maximum(referenceBox[:2], candidateBox[:2]), 0,
            )
            intersection = float(np.prod(intersectionSize))
            referenceArea = float(np.prod(referenceBox[2:] - referenceBox[:2]))
            candidateArea = float(np.prod(candidateBox[2:] - candidateBox[:2]))
            iou = intersection / (referenceArea + candidateArea - intersection)
            if iou >= iouThreshold:
                pairs.append((iou, referenceIndex, candidateIndex))

    usedReference, usedCandidate, matchedIous = set(), set(), []
    for iou, referenceIndex, candidateIndex in sorted(pairs, reverse=True):
        if referenceIndex not in usedReference and candidateIndex not in usedCandidate:
            usedReference.add(referenceIndex)
            usedCandidate.add(candidateIndex)
            matchedIous.append(iou)

    referenceCount = len(reference["boxes"])
    candidateCount = len(candidate["boxes"])
    matchedCount = len(matchedIous)
    return {
        "matched": matchedCount,
        "phone_only": referenceCount - matchedCount,
        "candidate_only": candidateCount - matchedCount,
        "fraction_phone_matched": matchedCount / referenceCount if referenceCount else None,
        "fraction_candidate_matched": matchedCount / candidateCount if candidateCount else None,
        "mean_matched_iou": float(np.mean(matchedIous)) if matchedIous else None,
    }
