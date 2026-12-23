from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from sources import Box, Candidate


@dataclass(frozen=True)
class ValidatedImage:
    candidate: Candidate
    size: tuple[int, int]
    boxes: tuple[Box, ...]
    file_sha256: str
    pixels_sha256: str
    phash: int
    thumbnail: np.ndarray


def bounded_box(box, width, height, tolerance):
    x1, y1, x2, y2 = box
    if not all(math.isfinite(value) for value in box) or x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid rectangle {box}")
    if (x1 < -tolerance or y1 < -tolerance
            or x2 > width + tolerance or y2 > height + tolerance):
        raise ValueError(f"Rectangle {box} extends outside {width}x{height}")
    clipped = max(0.0, x1), max(0.0, y1), min(width, x2), min(height, y2)
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        raise ValueError(f"Rectangle {box} has no area inside the image")
    return clipped


def read_yolo(path, keep, size):
    width, height = size
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            category, center_x, center_y, box_width, box_height = line.split()
            category = int(category)
            if category < 0:
                raise ValueError(f"Negative class ID {category}")
            if category not in keep:
                continue
            cx, cy, w, h = map(float, (center_x, center_y, box_width, box_height))
            tolerance = max(width, height) * 1e-5
            boxes.append(bounded_box(
                ((cx - w / 2) * width, (cy - h / 2) * height,
                 (cx + w / 2) * width, (cy + h / 2) * height),
                width, height, tolerance,
            ))
        except ValueError as error:
            raise ValueError(f"{path.name}:{line_number}: {error}") from error
    return boxes


def load_rgb(stream, candidate):
    with Image.open(stream) as original:
        orientation = original.getexif().get(274, 1)
        if orientation != 1 and candidate.annotation_format != "negative":
            # Positive annotations without a confirmed coordinate orientation are ambiguous.
            raise ValueError(f"EXIF orientation {orientation} requires annotation review")
        return ImageOps.exif_transpose(original).convert("RGB")


def read_boxes(candidate, size):
    if candidate.declared_size is not None and candidate.declared_size != size:
        raise ValueError(f"Annotation size {candidate.declared_size} differs from image {size}")
    if candidate.annotation_format == "negative":
        return ()
    if candidate.annotation_format == "yolo":
        boxes = read_yolo(candidate.annotation, candidate.classes, size)
    else:
        width, height = size
        boxes = [bounded_box((x, y, x + w, y + h), width, height, 1.0)
                 for x, y, w, h in candidate.rectangles]
    if not boxes:
        raise ValueError("No mobile robot annotation")
    return tuple(dict.fromkeys(boxes))


def pixel_digest(image):
    digest = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


_PIXEL_POSITIONS = np.arange(32) + 0.5
_DCT_BASIS = np.cos(np.pi / 32 * np.arange(8)[:, None] * _PIXEL_POSITIONS)
_DCT_BASIS[0] /= np.sqrt(2)


def perceptual_hash(image):
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low_frequencies = (_DCT_BASIS @ np.asarray(gray) @ _DCT_BASIS.T).ravel()[1:]
    bits = low_frequencies > np.median(low_frequencies)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def inspect_image(candidate):
    content = candidate.image.read_bytes()
    image = load_rgb(BytesIO(content), candidate)
    boxes = read_boxes(candidate, image.size)
    thumbnail = image.resize((48, 48), Image.Resampling.BILINEAR)
    return ValidatedImage(
        candidate, image.size, boxes, hashlib.sha256(content).hexdigest(),
        pixel_digest(image), perceptual_hash(image), np.asarray(thumbnail, dtype=np.int16),
    )


def intersection_over_union(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union


def normalized_boxes(item):
    width, height = item.size
    return [(x1 / width, y1 / height, x2 / width, y2 / height)
            for x1, y1, x2, y2 in item.boxes]


def similar(first, second, thresholds):
    if (first.phash ^ second.phash).bit_count() > thresholds["phash_distance"]:
        return False
    if np.abs(first.thumbnail - second.thumbnail).mean() > thresholds["mean_rgb_difference"]:
        return False
    if not first.boxes or not second.boxes:
        return True
    first_boxes, second_boxes = normalized_boxes(first), normalized_boxes(second)
    if len(first_boxes) != len(second_boxes):
        return False
    minimum = thresholds["box_iou"]
    return all(
        any(intersection_over_union(box, other) >= minimum for other in others)
        for boxes, others in ((first_boxes, second_boxes), (second_boxes, first_boxes))
        for box in boxes
    )


def letterbox(image, boxes, size):
    width, height = image.size
    scale = min(size / width, size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((resized_width, resized_height), Image.Resampling.BILINEAR),
                 (left, top))
    sx, sy = resized_width / width, resized_height / height
    mapped = [(x1 * sx + left, y1 * sy + top, x2 * sx + left, y2 * sy + top)
              for x1, y1, x2, y2 in boxes]
    return canvas, mapped


def export_label(boxes, size):
    lines = []
    for x1, y1, x2, y2 in boxes:
        values = ((x1 + x2) / (2 * size), (y1 + y2) / (2 * size),
                  (x2 - x1) / size, (y2 - y1) / size)
        lines.append("0 " + " ".join(f"{value:.10f}" for value in values) + "\n")
    return "".join(lines)
