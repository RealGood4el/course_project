"""Read-only inventory and integrity checks for images, YOLO, COCO and SQLite."""
import csv
import hashlib
import io
import itertools
import json
import math
import os
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dataset_audit"
SPLITS = ("train", "val", "test")
NAMES = {
    "custom": "custom_dataset", "robot_detection": "RobotDetection",
    "robocup_msl": "RoboCup MSL", "robomaster": "RoboMaster",
    "roco_small": "ROCO Small", "oist": "OIST", "negative": "Фоновая выборка",
    "final": "Итоговый набор", "base": "Сборка 640 × 640",
    "revised": "Редакция review1", "archived": "Архив 320 × 320", "train": "Обучение", "val": "Валидация",
    "test": "Тестирование",
}
ISSUE_FIELDS = ("version", "source", "split", "image", "annotation", "code",
                "status", "detail", "related", "evidence")
DUP_FIELDS = ("version", "method", "status", "cross_split", "split_a", "split_b",
              "source_a", "source_b", "image_a", "image_b", "distance", "mean_rgb_difference",
              "detail")
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jfif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
COORDS = ("xmin", "ymin", "xmax", "ymax")
YOLO_TOLERANCE = 1e-5
CSV_ROUNDOFF_PX = 1e-10


def path_text(path):
    if not path:
        return ""
    return Path(os.path.relpath(path, ROOT)).as_posix() if Path(path).drive == ROOT.drive else str(path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(name, fields, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tree(path, suffixes):
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


@dataclass
class Frame:
    path: Path
    version: str
    source: str
    split: str = ""
    meta: dict = field(default_factory=dict)
    label: Path | None = None
    state: str = "missing"
    size: tuple | None = None
    image_format: str = ""
    channels: int | None = None
    mode: str = ""
    file_hash: str = ""
    pixel_hash: str = ""
    phash: int | None = None
    thumbnail: np.ndarray | None = None
    boxes: list = field(default_factory=list)
    csv_boxes: list = field(default_factory=list)
    collisions: int | None = None
    flipped_collisions: int | None = None
    orientation: int | None = None


def issue(log, frame, code, detail="", *, status="confirmed", related="", evidence="", annotation=None):
    log.append(dict(version=frame.version, source=frame.source, split=frame.split,
                    image=path_text(frame.path), annotation=path_text(annotation or frame.label),
                    code=code, status=status, detail=str(detail), related=str(related),
                    evidence=evidence))


def load_image(frame, issues, perceptual_hash, pixel_digest, *, fingerprints=True):
    try:
        data = frame.path.read_bytes()
        frame.file_hash = sha(data)
        with Image.open(io.BytesIO(data)) as opened:
            opened.verify()
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            frame.size, frame.mode = opened.size, opened.mode
            frame.channels, frame.image_format = len(opened.getbands()), opened.format
            frame.orientation = opened.getexif().get(274, 1)
            if fingerprints:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                frame.pixel_hash = pixel_digest(image)
                frame.phash = perceptual_hash(image)
                frame.thumbnail = np.asarray(image.resize((48, 48), Image.Resampling.BILINEAR),
                                             dtype=np.int16)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        issue(issues, frame, "unreadable_image", error)


def validate(frame, records, kind, issues, valid_classes=None, kept_classes=None):
    """Return parsed rows, retaining duplicates for distribution and encoder checks."""
    parsed = []
    observed = set()
    error_found = False
    for line, category, values in records:
        try:
            if kind in {"yolo", "csv"}:
                category = int(category)
            if category is None or (isinstance(category, int) and category < 0):
                raise ValueError(f"class={category}")
        except (ValueError, TypeError) as error:
            issue(issues, frame, f"{kind}_invalid_class", f"{line}: {category} ({error})")
            error_found = True
            continue
        if valid_classes is not None and category not in valid_classes:
            issue(issues, frame, f"{kind}_invalid_class", f"{line}: {category}")
            error_found = True
            continue
        try:
            a, b, c, d = map(float, values)
            if not all(map(math.isfinite, (a, b, c, d))):
                raise ValueError("NaN/Inf")
        except (ValueError, TypeError, OverflowError) as error:
            issue(issues, frame, f"{kind}_invalid_format", f"{line}: {error}")
            error_found = True
            continue
        box = (a, b, c, d)
        if kind == "yolo":
            box = (a - c / 2, b - d / 2, a + c / 2, b + d / 2)
        elif kind == "xywh":
            box = (a, b, a + c, b + d)
        x1, y1, x2, y2 = box
        signature = (category, box)
        if signature in observed:
            issue(issues, frame, f"{kind}_duplicate_row", f"{line}: class={category} box={box}")
        observed.add(signature)
        if x1 >= x2 or y1 >= y2:
            issue(issues, frame, f"{kind}_nonpositive_area", f"{line}: {box}")
            error_found = True
            continue
        extent = (1, 1) if kind == "yolo" else frame.size
        if extent:
            w, h = extent
            excursion = max(-x1, -y1, x2 - w, y2 - h)
            if excursion > 0:
                rounding = ((kind == "yolo" and excursion <= YOLO_TOLERANCE)
                            or (kind == "csv" and excursion <= CSV_ROUNDOFF_PX))
                issue(issues, frame, f"{kind}_bounds_rounding" if rounding else f"{kind}_out_of_bounds",
                      f"{line}: {box}; size={extent}; excess={excursion:.8g}",
                      status="review" if rounding else "confirmed")
                if not rounding:
                    error_found = True
                    continue
                x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
                if x1 >= x2 or y1 >= y2:
                    issue(issues, frame, f"{kind}_nonpositive_area", f"{line}: {box} (после отсечения)")
                    error_found = True
                    continue
        if kind == "yolo" and frame.size:
            w, h = frame.size
            x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
        parsed.append((category, x1, y1, x2, y2))
    if kind != "csv":
        if error_found:
            frame.state = "invalid"
        elif parsed:
            frame.state = "positive"
        else:
            frame.state = "negative"
    if kept_classes is not None and parsed and not any(row[0] in kept_classes for row in parsed):
        issue(issues, frame, "no_target_class", status="info")
    return parsed, error_found


def load_yolo(frame, label, issues, allowed=None, kept=None):
    frame.label = label
    if not label.is_file():
        issue(issues, frame, "missing_label")
        return
    try:
        lines = label.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        frame.state = "invalid"
        issue(issues, frame, "yolo_invalid_format", error)
        return
    records = []
    malformed = False
    for line, value in enumerate(lines, 1):
        fields = value.split()
        if not fields:
            continue
        if len(fields) != 5:
            issue(issues, frame, "yolo_invalid_format", f"{line}: {value}")
            malformed = True
            continue
        records.append((line, fields[0], fields[1:]))
    frame.boxes, _ = validate(frame, records, "yolo", issues, allowed, kept)
    if malformed:
        frame.state = "invalid"


def find_label_dir(root, image_dir):
    rel = image_dir.relative_to(root)
    return root.joinpath(*("labels" if part == "images" else part for part in rel.parts))


def inventory_pairs(root, image_dir, split, version, source, issues, loader, allowed, kept=None,
                    meta_by_path=None, fingerprints=True):
    label_dir = find_label_dir(root, image_dir)
    labels = set(tree(label_dir, {".txt"}))
    frames = []
    used = set()
    for path in tree(image_dir, IMAGE_EXTENSIONS):
        meta = (meta_by_path or {}).get(path, {})
        frame = Frame(path, version, meta.get("source", source), split, meta)
        label = label_dir / path.relative_to(image_dir).with_suffix(".txt")
        if label in used:
            issue(issues, frame, "label_shared_by_multiple_images", annotation=label)
        used.add(label)
        loader(frame, issues, fingerprints=fingerprints)
        load_yolo(frame, label, issues, allowed, kept)
        frames.append(frame)
    for label in sorted(labels - used):
        issue(issues, Frame(None, version, source, split, label=label), "orphan_label")
    return frames, labels


def list_class_ids(base, yaml):
    for yaml_name in ("data.yaml", "dataset.yaml"):
        path = base / yaml_name
        if path.is_file():
            conf = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
            names = conf.get("names")
            if isinstance(names, dict):
                return set(map(int, names))
            if isinstance(names, list):
                return set(range(len(names)))
            if isinstance(conf.get("nc"), int):
                return set(range(conf["nc"]))
    return None


def scan_raw(source, base, log, loader, yaml):
    name, kind = source["name"], source["format"]
    frames, labels = [], set()
    if kind == "yolo":
        allowed = list_class_ids(base, yaml)
        if allowed is None:
            issue(log, Frame(base, "raw", name), "class_vocabulary_unavailable",
                  "Проверка ограничена форматом и неотрицательностью ID.", status="info")
        for folder in source.get("folders", [""]):
            image_dir = base / folder / "images"
            if not image_dir.is_dir():
                issue(log, Frame(image_dir, "raw", name, folder), "missing_source_folder")
            batch, files = inventory_pairs(base, image_dir, folder, "raw", name, log, loader,
                                           allowed, set(source["classes"]))
            frames.extend(batch)
            labels.update(files)
        return frames, labels
    if kind == "coco":
        label = base / source["annotation"]
        labels = {label} if label.is_file() else set()
        index, annotations, categories = {}, defaultdict(list), {}
        if labels:
            try:
                data = read_json(label)
                categories = {entry["id"]: entry["name"] for entry in data["categories"]}
                seen_ids = set()
                for entry in data["images"]:
                    key = PurePosixPath(entry["file_name"].replace(chr(92), "/")).as_posix().casefold()
                    if key in index or entry["id"] in seen_ids:
                        issue(log, Frame(None, "raw", name, label=label), "duplicate_coco_image", key)
                    index[key] = entry
                    seen_ids.add(entry["id"])
                for entry in data["annotations"]:
                    if entry["image_id"] not in seen_ids:
                        issue(log, Frame(None, "raw", name, label=label), "orphan_annotation_row", entry)
                        continue
                    annotations[entry["image_id"]].append(
                        (entry.get("id"), categories.get(entry["category_id"]), entry.get("bbox", [])))
            except (OSError, ValueError, KeyError, TypeError) as error:
                issue(log, Frame(None, "raw", name, label=label), "invalid_annotation_container", error)
        image_dir = base / "images"
        if not image_dir.is_dir():
            issue(log, Frame(image_dir, "raw", name), "missing_source_folder")
        for path in tree(image_dir, IMAGE_EXTENSIONS):
            frame = Frame(path, "raw", name, label=label)
            loader(frame, log)
            entry = index.pop(path.relative_to(image_dir).as_posix().casefold(), None)
            if entry is None:
                issue(log, frame, "missing_label")
            else:
                size = (entry.get("width"), entry.get("height"))
                if frame.size and size != frame.size:
                    issue(log, frame, "annotation_size_mismatch", f"{size} vs {frame.size}")
                frame.boxes, _ = validate(frame, annotations[entry["id"]], "xywh", log,
                                          set(categories.values()), set(source["classes"]))
            frames.append(frame)
        for key in index:
            issue(log, Frame(None, "raw", name, label=label), "orphan_label", key)
        return frames, labels
    return scan_sql_sources(source, base, log, loader)


def scan_sql_sources(source, base, log, loader):
    from sources import DEEPLABEL_QUERY, YALA_QUERY

    frames, labels = [], set()
    name = source["name"]
    wanted = set(source.get("classes", source.get("exclude_classes", ())))
    for folder in source.get("folders", source.get("categories", {})):
        directory = base / folder
        if not directory.is_dir():
            issue(log, Frame(directory, "raw", name, folder), "missing_source_folder")
            continue
        paths = tree(directory, IMAGE_EXTENSIONS)
        txt_labels = {path for path in tree(directory, {".txt"})
                      if path.stem.casefold() not in {"classes", "readme", "obj.names"}}
        labels.update(txt_labels)
        labels.update(databases := sorted(p for p in directory.iterdir()
                                          if p.suffix.lower() in {".yala", ".lbldb"}))
        index = {}
        all_index = set()
        for database in databases:
            try:
                records = defaultdict(list)
                query = DEEPLABEL_QUERY if database.suffix == ".lbldb" else YALA_QUERY
                with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1",
                                             uri=True)) as db:
                    for n, (original, category, *box) in enumerate(db.execute(query), 1):
                        key = tuple(PurePosixPath(original.replace(chr(92), "/").casefold()).parts[-2:])
                        rows = records[key]
                        if category is not None or any(value is not None for value in box):
                            rows.append((n, category, box))
                for key, rows in records.items():
                    all_index.add(key)
                    if key not in index or (any(row[1] in wanted for row in rows)
                                            and not any(row[1] in wanted for row in index[key][1])):
                        index[key] = database, rows
            except (OSError, sqlite3.Error, TypeError, AttributeError) as error:
                issue(log, Frame(None, "raw", name, folder, label=database),
                      "invalid_annotation_container", error)
        seen = set()
        used = set()
        for path in paths:
            frame = Frame(path, "raw", name, folder)
            loader(frame, log)
            key = path.parent.name.casefold(), path.name.casefold()
            seen.add(key)
            txt = path.with_suffix(".txt")
            if txt in txt_labels and name != "negative":
                used.add(txt)
                load_yolo(frame, txt, log, list_class_ids(directory, __import__("yaml")),
                          set(source["yolo_classes"]))
            elif key in index:
                frame.label, rows = index[key]
                frame.boxes, bad = validate(frame, rows, "xywh", log)
                if name == "negative" and not bad:
                    if any(row[0] in wanted for row in frame.boxes):
                        issue(log, frame, "negative_has_robot")
                    else:
                        frame.meta["confirmed_target_background"] = True
            else:
                issue(log, frame, "missing_label")
            frames.append(frame)
        for key in sorted(all_index - seen):
            issue(log, Frame(None, "raw", name, folder, label=index[key][0]),
                  "orphan_label", "/".join(key))
        for label in sorted(txt_labels - used):
            issue(log, Frame(None, "raw", name, folder, label=label), "orphan_label")
    return frames, labels


def distribution(values):
    if len(values) == 0:
        return {}
    values = np.asarray(values, dtype=float)
    return {key: round(float(value), 9) for key, value in (
        ("min", values.min()), ("max", values.max()), ("mean", values.mean()),
        ("median", np.median(values)), ("p05", np.percentile(values, 5)),
        ("p95", np.percentile(values, 95)),
    )}


def frame_metrics(frames):
    dimensions = [(f.size[0], f.size[1]) for f in frames if f.size]
    sizes = Counter(f"{w}×{h}" for w, h in dimensions)
    boxes = [(f, row) for f in frames for row in f.boxes]
    geometry = defaultdict(list)
    for frame, (_, x1, y1, x2, y2) in boxes:
        if not frame.size:
            continue
        w, h = x2 - x1, y2 - y1
        for key, value in (("width_px", w), ("height_px", h), ("width_relative", w / frame.size[0]),
                           ("height_relative", h / frame.size[1]),
                           ("area_relative", (w / frame.size[0]) * (h / frame.size[1])),
                           ("aspect_w_h", w / h)):
            geometry[key].append(value)
    stats = dict(images=len(frames), readable_images=len(dimensions), unreadable_images=len(frames)-len(dimensions),
                 objects=len(boxes), positive_images=sum(f.state == "positive" for f in frames),
                 negative_images=sum(f.state == "negative" for f in frames),
                 images_missing_labels=sum(f.state == "missing" for f in frames),
                 images_invalid_labels=sum(f.state == "invalid" for f in frames),
                 confirmed_target_background=sum(f.meta.get("confirmed_target_background", False)
                                                 for f in frames),
                 image_bytes=sum(f.path.stat().st_size for f in frames),
                 formats=Counter(f.image_format for f in frames if f.image_format),
                 extensions=Counter(f.path.suffix.lower() for f in frames),
                 channels=Counter(f.channels for f in frames if f.channels),
                 modes=Counter(f.mode for f in frames if f.mode),
                 resolutions=sizes,
                 width_px=distribution([w for w, _ in dimensions]),
                 height_px=distribution([h for _, h in dimensions]),
                 megapixels=distribution([w*h/1e6 for w, h in dimensions]),
                 objects_per_image=Counter(len(f.boxes) for f in frames
                                           if f.state in {"positive", "negative"}),
                 classes=Counter(row[0] for _, row in boxes),
                 box_geometry={key: distribution(values) for key, values in geometry.items()},
                 collision_checked=sum(f.collisions is not None for f in frames),
                 collision_images=sum(bool(f.collisions) for f in frames),
                 collisions=sum(f.collisions or 0 for f in frames),
                 flipped_collision_images=sum(bool(f.flipped_collisions) for f in frames),
                 flipped_collisions=sum(f.flipped_collisions or 0 for f in frames))
    return stats, geometry


def duplicate_scan(frames, distance=5, difference=4.0):
    """Six disjoint 10/11-bit bands guarantee retrieval of every distance ≤ 5 pair."""
    exact = defaultdict(list)
    pixels = defaultdict(list)
    buckets = defaultdict(list)
    duplicates = []
    for i, frame in enumerate(frames):
        if frame.file_hash:
            for j in exact[frame.file_hash]:
                duplicates.append(pair(frames[j], frame, "sha256", detail=frame.file_hash))
            exact[frame.file_hash].append(i)
        if not frame.pixel_hash:
            continue
        for j in pixels[frame.pixel_hash]:
            if frames[j].file_hash != frame.file_hash:
                duplicates.append(pair(frames[j], frame, "pixels_sha256", detail=frame.pixel_hash))
        pixels[frame.pixel_hash].append(i)
        keys = [(band, (frame.phash >> (band * 11)) & 2047) for band in range(6)]
        candidates = set(itertools.chain.from_iterable(buckets[key] for key in keys))
        for j in sorted(candidates):
            other = frames[j]
            if frame.pixel_hash == other.pixel_hash:
                continue
            hamming = (frame.phash ^ other.phash).bit_count()
            if hamming <= distance:
                mad = float(np.abs(frame.thumbnail - other.thumbnail).mean())
                if mad <= difference:
                    duplicates.append(pair(other, frame, "visual", status="review",
                                           distance=hamming, mean_rgb_difference=round(mad, 5)))
        for key in keys:
            buckets[key].append(i)
    return duplicates


def pair(a, b, method, *, status="confirmed", distance="", mean_rgb_difference="", detail=""):
    return dict(version=a.version, method=method, status=status,
                cross_split=bool(a.split and b.split and a.split != b.split),
                split_a=a.split, split_b=b.split, source_a=a.source, source_b=b.source,
                image_a=path_text(a.path), image_b=path_text(b.path), distance=distance,
                mean_rgb_difference=mean_rgb_difference, detail=detail)
