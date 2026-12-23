from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


IMAGE_SUFFIXES = {".bmp", ".jfif", ".jpeg", ".jpg", ".png", ".webp"}
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Candidate:
    source: str
    image: Path
    annotation: Path | None
    annotation_format: str
    group: str
    origin: str = ""
    frame: str = ""
    classes: tuple[int, ...] = ()
    rectangles: tuple[Box, ...] = ()
    declared_size: tuple[int, int] | None = None


def natural_key(value):
    value = str(value).casefold()
    return tuple(int(part) if part.isdecimal() else part
                 for part in re.split(r"([0-9]+)", value))


def images_in(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory is missing: {folder}")
    return sorted(
        (path for path in folder.rglob("*")
         if path.suffix.casefold() in IMAGE_SUFFIXES and path.is_file()),
        key=lambda path: (natural_key(path.relative_to(folder).as_posix()), path.as_posix()),
    )


def record_issue(issues, source, image, code, detail, related=""):
    issues.append(dict(source=source, image=str(image), code=code,
                       detail=str(detail), related=str(related)))


def original_stem(path, roboflow):
    stem = path.stem
    if roboflow:
        stem = stem.split(".rf.", 1)[0]
        stem = re.sub(r"_(?:jpg|jpeg|png)$", "", stem, flags=re.IGNORECASE)
    return stem


def discover_yolo(root, source, issues, inventory):
    candidates = []
    for folder in source.get("folders", [""]):
        image_dir = root / folder / "images"
        label_dir = root / folder / "labels"
        images = images_in(image_dir)
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Label directory is missing: {label_dir}")
        labels = {path.relative_to(label_dir): path for path in label_dir.rglob("*.txt")}
        paired = set()
        for image in images:
            relative = image.relative_to(image_dir).with_suffix(".txt")
            label = labels.get(relative)
            if label is None:
                record_issue(issues, source["name"], image, "missing_label", relative)
                continue
            paired.add(relative)
            roboflow = source.get("roboflow", False)
            stem = original_stem(image, roboflow)
            group = source.get("group", stem)
            if "group_pattern" in source:
                match = re.fullmatch(source["group_pattern"], stem, re.IGNORECASE)
                if match is None:
                    raise ValueError(f"{image}: cannot identify its capture group")
                group = match[1]
            candidates.append(Candidate(
                source["name"], image, label, "yolo", group.casefold(), folder,
                stem.casefold() if roboflow else "", tuple(source["classes"]),
            ))
        for label in sorted(labels.keys() - paired, key=natural_key):
            record_issue(issues, source["name"], labels[label], "orphan_label",
                         "No matching image")
        inventory[folder or "."] = {"images": len(images), "labels": len(labels),
                                     "paired": len(paired), "format": "yolo"}
    return candidates


# Both database layouts store pixel top-left, width and height.
YALA_QUERY = """
    SELECT i.Path, c.Name, a.Tlx, a.Tly, a.Width, a.Height
    FROM Images AS i LEFT JOIN Annotations AS a ON a.ImageId = i.Id
    LEFT JOIN Classes AS c ON c.Id = a.ClassId ORDER BY i.Id, a.Id
"""
DEEPLABEL_QUERY = """
    SELECT i.path, c.name, a.x, a.y, a.width, a.height
    FROM images AS i LEFT JOIN labels AS a ON a.image_id = i.image_id
    LEFT JOIN classes AS c ON c.class_id = a.class_id ORDER BY i.image_id, a.label_id
"""


def read_database(path, classes):
    query = DEEPLABEL_QUERY if path.suffix == ".lbldb" else YALA_QUERY
    rectangles = defaultdict(list)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1",
                                 uri=True)) as connection:
        for original, name, x, y, width, height in connection.execute(query):
            parts = PurePosixPath(original.replace("\\", "/")).parts
            if len(parts) < 2:
                raise ValueError(f"{path}: image record has no parent directory: {original}")
            key = tuple(part.casefold() for part in parts[-2:])
            boxes = rectangles[key]
            if name is None and x is not None:
                raise ValueError(f"{path}: unknown class for {original}")
            if name in classes:
                boxes.append((x, y, width, height))
    return rectangles


def discover_robocup(root, source, issues, inventory):
    candidates = []
    negative = source["format"] == "negative"
    folders = source["categories"] if negative else source["folders"]
    classes = set(source["exclude_classes"] if negative else source["classes"])
    for folder in folders:
        base = root / folder
        images = images_in(base)
        by_key = {}
        formats = Counter()
        databases = sorted(path for path in base.iterdir()
                           if path.suffix in {".yala", ".lbldb"})
        for database in databases:
            for key, boxes in read_database(database, classes).items():
                previous = by_key.get(key)
                # Prefer populated YALA records. The DeepLabel database can fill gaps.
                if previous is None or (boxes and not previous[1]):
                    by_key[key] = (database, boxes)
        image_keys = {(image.parent.name.casefold(), image.name.casefold()) for image in images}
        for key in sorted(by_key.keys() - image_keys, key=lambda key: natural_key("/".join(key))):
            database, _ = by_key[key]
            record_issue(issues, source["name"], "/".join(key), "orphan_label", database)
        for image in images:
            key = (image.parent.name.casefold(), image.name.casefold())
            database, boxes = by_key.get(key, (None, ()))
            label = image.with_suffix(".txt")
            relative_parent = image.parent.relative_to(root).as_posix()
            group = source.get("group_overrides", {}).get(relative_parent, relative_parent)
            if negative:
                # The same COCO image ID can appear under multiple negative categories.
                if boxes:
                    record_issue(issues, source["name"], image, "negative_has_robot", database)
                    continue
                candidate = Candidate(source["name"], image, database, "negative",
                                      image.stem.casefold(), folder)
            elif label.is_file():
                candidate = Candidate(source["name"], image, label, "yolo", group, folder,
                                      classes=tuple(source["yolo_classes"]))
            elif boxes:
                candidate = Candidate(source["name"], image, database,
                                      database.suffix.removeprefix("."), group, folder,
                                      rectangles=tuple(boxes))
            else:
                code = "missing_label" if database is None else "no_robot_label"
                record_issue(issues, source["name"], image, code, group)
                continue
            candidates.append(candidate)
            formats[candidate.annotation_format] += 1
        inventory[folder] = {"images": len(images), "database_records": len(by_key),
                             "candidates": dict(formats),
                             "databases": [path.name for path in databases]}
    return candidates


def discover_coco(root, source, issues, inventory):
    label = root / source["annotation"]
    if not label.is_file():
        raise FileNotFoundError(f"COCO annotations missing: {label}. Set --oist-root.")
    data = json.loads(label.read_text(encoding="utf-8-sig"))
    categories = {entry["id"]: entry["name"] for entry in data["categories"]}
    wanted = set(source["classes"])
    if not wanted <= set(categories.values()):
        raise ValueError(f"{label}: missing categories {wanted - set(categories.values())}")
    by_id = {}
    for entry in data["images"]:
        if entry["id"] in by_id:
            raise ValueError(f"{label}: duplicate image ID {entry['id']}")
        by_id[entry["id"]] = entry
    by_name = {}
    for entry in by_id.values():
        name = PurePosixPath(entry["file_name"].replace("\\", "/")).as_posix().casefold()
        if name in by_name:
            raise ValueError(f"{label}: duplicate image path {name}")
        by_name[name] = entry
    boxes = defaultdict(list)
    for entry in data["annotations"]:
        category = categories.get(entry["category_id"])
        if category is None or entry["image_id"] not in by_id:
            raise ValueError(f"{label}: invalid category/image reference for {entry['id']}")
        if category in wanted:
            boxes[entry["image_id"]].append(tuple(entry["bbox"]))
    image_dir = root / "images"
    images = images_in(image_dir)
    candidates = []
    seen = set()
    for image in images:
        name = image.relative_to(image_dir).as_posix().casefold()
        entry = by_name.get(name)
        if entry is None:
            record_issue(issues, source["name"], image, "missing_label", label)
            continue
        seen.add(name)
        if not boxes[entry["id"]]:
            record_issue(issues, source["name"], image, "no_robot_label", label)
            continue
        candidates.append(Candidate(
            source["name"], image, label, "coco", source.get("group", image.stem),
            rectangles=tuple(boxes[entry["id"]]),
            declared_size=(entry["width"], entry["height"]),
        ))
    for name in sorted(by_name.keys() - seen, key=natural_key):
        record_issue(issues, source["name"], name, "orphan_label", label)
    inventory["."] = {"images": len(images), "indexed_images": len(by_id),
                      "annotations": len(data["annotations"]), "categories": categories,
                      "candidates": len(candidates), "format": "coco"}
    return candidates


def discover(root, source, issues, inventory):
    readers = {"yolo": discover_yolo, "robocup": discover_robocup,
               "negative": discover_robocup, "coco": discover_coco}
    candidates = readers[source["format"]](root, source, issues, inventory)
    # Sort Roboflow images by original frame, across the old split directories.
    return sorted(candidates, key=lambda candidate: (
        natural_key(candidate.frame or candidate.image.relative_to(root).as_posix()),
        candidate.image.as_posix(),
    ))
