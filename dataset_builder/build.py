from __future__ import annotations

import argparse
import csv
import json
import logging
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from random import Random
from statistics import median

from PIL import Image, ImageDraw

from imaging import export_label, inspect_image, letterbox, load_rgb, pixel_digest, read_yolo, similar
from sources import discover, record_issue
from splitting import SPLITS, apportion, group_key, split_groups


HERE = Path(__file__).resolve().parent
LOG = logging.getLogger("dataset_builder")
ISSUE_COLUMNS = ("source", "image", "code", "detail", "related")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def source_quota(source):
    if "categories" in source:
        return sum(source["categories"].values())
    return source["quota"]


def load_config(path, profile):
    settings = json.loads(path.read_text(encoding="utf-8-sig"))
    overrides = settings["profiles"][profile]
    sources = [{**source, **overrides.get(source["name"], {})} for source in settings["sources"]]
    names = [source["name"] for source in sources]
    if not sources or len(set(names)) != len(names) or overrides.keys() - set(names):
        raise ValueError("Source names must be distinct and match the profile overrides")
    if type(settings["image_size"]) is not int or settings["image_size"] < 1:
        raise ValueError("image_size must be a positive integer")
    if not 1 <= settings["jpeg_quality"] <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100")
    if type(settings["preview_per_source_split"]) is not int or settings["preview_per_source_split"] < 0:
        raise ValueError("preview_per_source_split must be a nonnegative integer")
    thresholds = settings["duplicates"]
    distance = thresholds["phash_distance"]
    if (type(distance) is not int or not 0 <= distance <= 63
            or not 0 <= thresholds["mean_rgb_difference"] <= 255
            or not 0 <= thresholds["box_iou"] <= 1):
        raise ValueError("Invalid perceptual duplicate thresholds")
    weights = settings["split_weights"]
    if set(weights) != set(SPLITS) or any(type(v) is not int or v <= 0 for v in weights.values()):
        raise ValueError("Give each of train, val and test a positive integer weight")
    for source in sources:
        quotas = list(source["categories"].values()) if "categories" in source else [source["quota"]]
        if not quotas or any(type(quota) is not int or quota <= 0 for quota in quotas):
            raise ValueError(f"{source['name']}: quotas must be positive integers")
        parts = source.get("parts", 1)
        if type(parts) is not int or not 1 <= parts <= source_quota(source):
            raise ValueError(f"{source['name']}: invalid number of sampling parts")
        if source.get("strategy", "random") not in {"random", "coverage", "all"}:
            raise ValueError(f"{source['name']}: unknown sampling strategy")
        if "fixed_split" in source and source["fixed_split"] not in SPLITS:
            raise ValueError(f"{source['name']}: unknown fixed split")
    return settings, sources


def sampling_buckets(source, candidates):
    if "categories" in source:
        by_category = defaultdict(list)
        for candidate in candidates:
            by_category[candidate.origin].append(candidate)
        return [(name, quota, by_category[name]) for name, quota in source["categories"].items()]
    parts = source.get("parts", 1)
    quotas = apportion(source["quota"], [1] * parts)
    boundaries = [len(candidates) * index // parts for index in range(parts + 1)]
    return [(str(index + 1), quota, candidates[boundaries[index]:boundaries[index + 1]])
            for index, quota in enumerate(quotas)]


def shuffle_bucket(candidates, strategy, rng):
    candidates = candidates.copy()
    rng.shuffle(candidates)
    if strategy == "coverage":
        seen = Counter()

        def capture_round(candidate):
            seen[candidate.group] += 1
            return seen[candidate.group]

        candidates.sort(key=capture_round)
    return candidates


class Selection:
    def __init__(self, protected, thresholds, issues):
        self.protected = protected
        self.thresholds = thresholds
        self.issues = issues
        self.items = []
        self.buckets = {}
        self.hashes = {}
        self.frames = {}
        self.group_links = []
        self.attempted = Counter()

    def add(self, candidate, bucket):
        self.attempted[candidate.source] += 1
        try:
            item = inspect_image(candidate)
        except (OSError, ValueError, UnicodeError, TypeError, Image.DecompressionBombError) as error:
            record_issue(self.issues, candidate.source, candidate.image, "invalid_frame", error)
            return False

        frame_key = (candidate.source, candidate.frame)
        previous = self.frames.get(frame_key) if candidate.frame else None
        if previous is not None:
            record_issue(self.issues, candidate.source, candidate.image, "same_original_frame",
                         "Roboflow export of the same original frame", previous.candidate.image)
            return False
        for code, digest in (("same_file_sha256", item.file_sha256),
                             ("same_pixels_sha256", item.pixels_sha256)):
            previous = self.hashes.get((code, digest))
            if previous is not None:
                record_issue(self.issues, candidate.source, candidate.image, code,
                             "Exact duplicate", previous.candidate.image)
                return False
        for previous in self.items:
            if not similar(item, previous, self.thresholds):
                continue
            if candidate.source in self.protected and previous.candidate.source in self.protected:
                self.group_links.append((group_key(candidate), group_key(previous.candidate)))
                record_issue(self.issues, candidate.source, candidate.image, "similar_kept",
                             "Both sources require complete coverage; use the same split",
                             previous.candidate.image)
                continue
            record_issue(self.issues, candidate.source, candidate.image, "similar_replaced",
                         "Perceptual hash, thumbnail and bounding box comparison",
                         previous.candidate.image)
            return False
        self.items.append(item)
        self.buckets[candidate.image] = bucket
        self.hashes[("same_file_sha256", item.file_sha256)] = item
        self.hashes[("same_pixels_sha256", item.pixels_sha256)] = item
        if candidate.frame:
            self.frames[frame_key] = item
        return True


def select(sources, candidates, settings, issues):
    rng = Random(settings["seed"])
    protected = {source["name"] for source in sources if source.get("strategy") == "all"}
    selection = Selection(protected, settings["duplicates"], issues)
    counts = {}
    for source in sorted(sources, key=lambda source: source["name"] not in protected):
        name = source["name"]
        strategy = source.get("strategy", "random")
        counts[name] = {}
        for bucket, quota, pool in sampling_buckets(source, candidates[name]):
            if strategy == "all" and quota != len(pool):
                raise ValueError(f"{name}: all mode has {len(pool)} candidates, expected {quota}")
            accepted = 0
            for candidate in shuffle_bucket(pool, strategy, rng):
                if selection.add(candidate, bucket):
                    accepted += 1
                if accepted == quota:
                    break
            counts[name][bucket] = {"available": len(pool), "target": quota, "selected": accepted}
            if accepted != quota:
                raise ValueError(f"{name}/{bucket}: selected {accepted} valid frames of {quota}")
        LOG.info("%s: selected %d frames", name, source_quota(source))
    return selection, counts


def write_previews(stage, rows, counts, boxes_by_id, settings):
    draw_count = settings["preview_per_source_split"]
    if draw_count <= 0:
        return
    rng = Random(settings["seed"])
    previews = stage / "previews"
    previews.mkdir()
    by_source = sorted(rows, key=lambda row: row["source"])
    for source, sample_rows in groupby(by_source, key=lambda row: row["source"]):
        items = list(sample_rows)
        samples = []
        for split in SPLITS:
            take_from = [row for row in items if row["split"] == split]
            take = min(draw_count, len(take_from))
            samples.extend(rng.sample(take_from, take))
        width, header, columns = 240, 40, min(4, len(samples))
        grid_rows = (len(samples) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * width, grid_rows * (width + header)), "#20252b")
        draw_sheet = ImageDraw.Draw(sheet)
        for index, row in enumerate(samples):
            offset_x = index % columns * width
            offset_y = index // columns * (width + header)
            with Image.open(stage / row["path"]) as opened:
                frame = opened.copy()
            draw = ImageDraw.Draw(frame)
            for box in boxes_by_id[row["image_id"]]:
                draw.rectangle(box, outline="#4aff7b", width=2)
            sheet.paste(frame.resize((width, width), Image.Resampling.LANCZOS),
                        (offset_x, offset_y + header))
            identifier = row["image_id"]
            detail = f"{row['split']} | {identifier} | {counts[identifier]} robots"
            draw_sheet.text((offset_x + 6, offset_y + 5), detail, fill="white")
            draw_sheet.text((offset_x + 6, offset_y + 21), Path(row["original"]).name[:31],
                            fill="#bcc5d0")
        sheet.save(previews / f"{source}.jpeg", quality=92)


def verify_export(stage, rows, boxes_by_id, size):
    seen_pixels = set()
    paths = {kind: set() for kind in ("images", "labels")}
    for row in rows:
        image_path = stage / row["path"]
        label_path = stage / row["label_path"]
        paths["images"].add(image_path)
        paths["labels"].add(label_path)
        with Image.open(image_path) as frame:
            if frame.format != "JPEG" or frame.size != (size, size):
                raise ValueError(f"Unexpected output image format or size: {image_path}")
            digest = pixel_digest(frame)
            if digest in seen_pixels:
                raise ValueError(f"Duplicate image after JPEG conversion: {image_path}")
            seen_pixels.add(digest)
        if any(line.split()[0] != "0"
               for line in label_path.read_text(encoding="ascii").splitlines() if line.strip()):
            raise ValueError(f"Unexpected output class: {label_path}")
        boxes = read_yolo(label_path, {0}, (size, size))
        expected = boxes_by_id[row["image_id"]]
        if len(boxes) != len(expected) or any(
            abs(actual - target) > size * 1e-8
            for box, reference in zip(boxes, expected)
            for actual, target in zip(box, reference)
        ):
            raise ValueError(f"Output rectangles differ from the expected coordinates: {label_path}")
    for kind, expected in paths.items():
        found = {path for path in (stage / kind).rglob("*") if path.is_file()}
        if found != expected or len(found) != len(rows):
            raise ValueError(f"Unexpected file count under {kind}")


def export(stage, selection, split_mapping, settings):
    size = settings["image_size"]
    for split in SPLITS:
        (stage / "images" / split).mkdir(parents=True)
        (stage / "labels" / split).mkdir(parents=True)
    rows = []
    annotations = []
    boxes_by_id = {}
    for index, item in enumerate(selection.items):
        candidate = item.candidate
        split, group = split_mapping[index]
        identifier = f"{index + 1:07d}"
        image_path = f"images/{split}/{identifier}.jpeg"
        label_path = f"labels/{split}/{identifier}.txt"
        image = load_rgb(candidate.image, candidate)
        if image.size != item.size or pixel_digest(image) != item.pixels_sha256:
            raise ValueError(f"Source image changed during the build: {candidate.image}")
        image, boxes = letterbox(image, item.boxes, size)
        image.save(stage / image_path, quality=settings["jpeg_quality"])
        (stage / label_path).write_text(export_label(boxes, size), encoding="ascii", newline="\n")
        rows.append(dict(
            image_id=identifier, path=image_path, label_path=label_path, source=candidate.source,
            group=group, source_group=candidate.group, split=split, source_folder=candidate.origin,
            sampling_part=selection.buckets[candidate.image],
            original=str(candidate.image), annotation=str(candidate.annotation or ""),
            annotation_format=candidate.annotation_format, original_frame=candidate.frame,
            original_width=item.size[0], original_height=item.size[1],
            file_sha256=item.file_sha256, pixel_sha256=item.pixels_sha256,
        ))
        boxes_by_id[identifier] = boxes
        for x1, y1, x2, y2 in boxes:
            annotations.append(dict(image_id=identifier, class_id=0, xmin=x1, ymin=y1, xmax=x2, ymax=y2))
    verify_export(stage, rows, boxes_by_id, size)
    write_csv(stage / "images.csv", rows[0], rows)
    write_csv(stage / "annotations.csv", ("image_id", "class_id", "xmin", "ymin", "xmax", "ymax"), annotations)
    (stage / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: mobile_robot\n",
        encoding="utf-8",
    )
    counts = {identifier: len(boxes) for identifier, boxes in boxes_by_id.items()}
    write_previews(stage, rows, counts, boxes_by_id, settings)
    return rows, counts, annotations


def summarize(rows, counts, annotations):
    result = {}
    for key in ("split", "source", "source_by_split"):
        subsets = defaultdict(list)
        for row in rows:
            label = f"{row['source']}/{row['split']}" if key == "source_by_split" else row[key]
            subsets[label].append(row)
        result[key] = {}
        for name, subset in sorted(subsets.items()):
            amounts = [counts[row["image_id"]] for row in subset]
            result[key][name] = {"images": len(subset), "negatives": amounts.count(0),
                                 "objects": sum(amounts), "groups": len({row["group"] for row in subset})}
    sizes = {
        "width": [row["xmax"] - row["xmin"] for row in annotations],
        "height": [row["ymax"] - row["ymin"] for row in annotations],
    }
    result["box_size_pixels"] = {
        name: {"min": min(values), "median": median(values), "max": max(values)}
        for name, values in sizes.items() if values
    }
    return result


def build(config_path, profile, output, oist_root=None):
    config_path, output = config_path.resolve(), output.resolve()
    settings, sources = load_config(config_path, profile)
    raw_root = (config_path.parent / settings["raw_root"]).resolve()
    roots = {source["name"]: (raw_root / source["root"]).resolve() for source in sources}
    if oist_root is not None:
        if "oist" not in roots:
            raise ValueError("The configuration has no OIST source")
        roots["oist"] = oist_root.resolve()
    for source_root in {raw_root, *roots.values()}:
        if output.is_relative_to(source_root) or source_root.is_relative_to(output):
            raise ValueError(f"Output overlaps an input directory: {source_root}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    issues = []
    inventory = {}
    try:
        with tempfile.TemporaryDirectory(prefix=".yolo-build-", dir=output.parent) as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            handler = logging.FileHandler(stage / "build.log", encoding="utf-8")
            LOG.addHandler(handler)
            try:
                candidates = {}
                for source in sources:
                    name = source["name"]
                    inventory[name] = {"root": str(roots[name]), "folders": {}}
                    candidates[name] = discover(roots[name], source, issues, inventory[name]["folders"])
                    inventory[name]["indexed_candidates"] = len(candidates[name])
                    LOG.info("%s: indexed %d candidates", name, len(candidates[name]))
                selection, part_counts = select(sources, candidates, settings, issues)
                fixed = {source["name"]: source["fixed_split"] for source in sources if "fixed_split" in source}
                split_mapping, targets = split_groups(
                    selection.items, selection.group_links, fixed, settings["split_weights"], settings["seed"],
                )
                rows, counts, annotations = export(stage, selection, split_mapping, settings)
                if Counter(row["split"] for row in rows) != Counter(targets):
                    raise ValueError("Output split sizes differ from their targets")
                statistics = summarize(rows, counts, annotations)
                statistics.update(profile=profile, seed=settings["seed"], image_size=settings["image_size"],
                                  images=len(rows), objects=len(annotations), targets=targets,
                                  sampling=part_counts, attempted=dict(selection.attempted),
                                  issue_counts=dict(Counter(issue["code"] for issue in issues)))
                write_json(stage / "inventory.json", inventory)
                write_json(stage / "statistics.json", statistics)
                write_csv(stage / "issues.csv", ISSUE_COLUMNS, issues)
                write_json(stage / "build_config.json", {
                    **{key: value for key, value in settings.items() if key not in {"profiles", "sources"}},
                    "raw_root": str(raw_root), "sources": sources,
                    "profile": profile, "source_roots": {name: str(root) for name, root in roots.items()},
                })
                LOG.info("Verified %d JPEG/YOLO pairs, %d boxes, splits %s",
                         len(rows), len(annotations), targets)
            finally:
                LOG.removeHandler(handler)
                handler.close()
            stage.rename(output)
    except Exception as error:
        with tempfile.NamedTemporaryFile(prefix=f"{output.name}.failed-", suffix=".json",
                                         dir=output.parent, delete=False, mode="w", encoding="utf-8") as failure:
            json.dump({"error": str(error), "inventory": inventory, "issues": issues},
                      failure, ensure_ascii=False, indent=2)
        LOG.error("Diagnostic report: %s", failure.name)
        raise
    return statistics


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a grouped, single-class YOLO dataset",
        epilog=("Example: python kursa4/dataset_builder/build.py --profile full_custom "
                "--oist-root D:/Downloads/dataset-root --output kursa4/dataset_builder/output/experiment"),
    )
    parser.add_argument("--config", type=Path, default=HERE / "config.json",
                        help="JSON configuration (defaults to config.json beside this script)")
    parser.add_argument("--profile", default="table",
                        help="Profile from the config (default: table; full_custom includes all custom frames)")
    parser.add_argument("--oist-root", type=Path, help="OIST directory with images/ and the COCO JSON")
    parser.add_argument("--output", type=Path, help="New directory for the exported dataset")
    args = parser.parse_args(argv)
    output = args.output or HERE / "output" / f"yolo_{args.profile}"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        build(args.config, args.profile, output, args.oist_root)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        LOG.error("%s", error)
        return 1
    LOG.info("Dataset saved to %s", output.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
