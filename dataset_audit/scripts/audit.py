"""Compare the active data and saved versions without editing input files."""
import argparse
import itertools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from functools import partial

from inventory import (
    COORDS, DUP_FIELDS, ISSUE_FIELDS, NAMES, OUT, ROOT, SPLITS, Frame, duplicate_scan,
    frame_metrics, inventory_pairs, issue, list_class_ids, load_image, pair, path_text,
    read_csv, read_json, scan_raw, sha, validate, write_csv,
)

MPL_CACHE = tempfile.TemporaryDirectory(prefix="dataset_audit_matplotlib_")
os.environ.setdefault("MPLCONFIGDIR", MPL_CACHE.name)
sys.path[:0] = [str(ROOT), str(ROOT / "dataset_builder")]

import numpy as np
import torch
import yaml
from imaging import perceptual_hash, pixel_digest
from src.target_encoder import encode_targets
from presentation import render
from reporting import save_reports

FINAL = ROOT / "dataset"
BASE = ROOT / "dataset_builder/output/yolo_1000_full_custom"
REVISED = BASE.with_name(BASE.name + "_copy")
BUILDER = ROOT / "dataset_builder/config.json"
OLD_AUDIT = ROOT.parent / "dataset_audit_exp15"
CHANGE_FIELDS = ("transition", "change", "source", "image_id", "before_split", "after_split",
                 "before_images", "after_images", "before_boxes", "after_boxes", "evidence", "reason")
LOADER = partial(load_image, perceptual_hash=perceptual_hash, pixel_digest=pixel_digest)


def scan_prepared(root, version, issues, image_size, stride):
    image_csv = root / "images.csv"
    annotation_csv = root / "annotations.csv"
    metadata = {}
    unique_ids = set()
    for row in read_csv(image_csv):
        path = root / row["path"]
        frame = Frame(path, version, row.get("source", ""), row["split"])
        if path in metadata:
            issue(issues, frame, "duplicate_image_path_csv", evidence=path_text(image_csv))
        if row["image_id"] in unique_ids:
            issue(issues, frame, "duplicate_image_id_csv", evidence=path_text(image_csv))
        unique_ids.add(row["image_id"])
        metadata[path] = row
    annotations = defaultdict(list)
    for line, row in enumerate(read_csv(annotation_csv), 2):
        annotations[row["image_id"]].append((line, row["class_id"], [row[k] for k in COORDS]))
    for ident in sorted(annotations.keys() - unique_ids):
        issue(issues, Frame(None, version, "", label=annotation_csv), "orphan_annotation_row",
              f"{ident}: {len(annotations[ident])}")
    config_classes = list_class_ids(root, yaml)
    frames, labels = [], {}
    for split in SPLITS:
        parents = (root / ("valid" if split == "val" else split) / "images", root / "images" / split)
        existing = [path for path in parents if path.is_dir()]
        labels[split] = set()
        if not existing:
            issue(issues, Frame(parents[0], version, "", split), "missing_split")
        for image_dir in existing:
            batch, files = inventory_pairs(root, image_dir, split, version, "unknown", issues, LOADER,
                                           config_classes, meta_by_path=metadata,
                                           fingerprints=version not in {"revised", "archived"})
            frames.extend(batch)
            labels[split].update(files)
    for path in sorted(metadata.keys() - {f.path for f in frames}):
        row = metadata[path]
        issue(issues, Frame(path, version, row.get("source", ""), row["split"]), "missing_image_csv",
              evidence=path_text(image_csv))
    yolo_vs_csv_shapes = Counter()
    for f in frames:
        if not f.meta:
            issue(issues, f, "image_not_listed_csv", evidence=path_text(image_csv))
            continue
        if f.meta["split"] != f.split:
            issue(issues, f, "split_mismatch_csv", f'{f.meta["split"]} vs {f.split}')
        if f.meta.get("label_path") and root / f.meta["label_path"] != f.label:
            issue(issues, f, "label_path_mismatch_csv", f.meta["label_path"])
        rows = annotations[f.meta["image_id"]]
        f.csv_boxes, bad = validate(f, rows, "csv", issues, config_classes)
        by_yolo, by_csv = sorted(f.boxes), sorted(f.csv_boxes)
        tolerance = max(f.size or (1, 1)) * 1.5e-5
        if len(by_yolo) != len(by_csv) or any(
                y[0] != c[0] or not np.allclose(y[1:], c[1:], atol=tolerance, rtol=0)
                for y, c in zip(by_yolo, by_csv)):
            issue(issues, f, "yolo_csv_mismatch", f"{len(f.boxes)} vs {len(f.csv_boxes)}; "
                  f"допуск координат {tolerance:.6g} пикс.", evidence=path_text(annotation_csv))
        if version != "final" or not f.size:
            continue
        if f.size != (image_size, image_size):
            issue(issues, f, "unexpected_training_size", f"{f.size}; ожидалось {image_size}×{image_size}")
            continue
        # The dataset ignores class IDs when constructing the tensor. If a class is
        # invalid, still check finite, valid coordinates using the actual encoder.
        if len(f.csv_boxes) != len(rows) or bad:
            issue(issues, f, "encoder_input_not_checked", "Некорректная запись CSV", status="info")
            continue
        boxes = torch.tensor([box[1:] for box in f.csv_boxes], dtype=torch.float32).reshape(-1, 4)
        yolo_vs_csv_shapes[f.split] += len(rows)
        check_target(f, boxes, image_size, stride, issues)
    return frames, labels, dict(yolo_vs_csv_shapes)


def check_target(frame, boxes, image_size, stride, issues):
    flipped = boxes.clone()
    flipped[:, [0, 2]] = image_size - boxes[:, [2, 0]]
    for key, tensor in (("collisions", boxes), ("flipped_collisions", flipped)):
        try:
            target, count = encode_targets(tensor, image_size=image_size, stride=stride)
        except (ValueError, IndexError, OverflowError) as error:
            issue(issues, frame, "encoder_rejected_box", f"{key}: {error}")
            continue
        setattr(frame, key, count)
        if count:
            groups = defaultdict(list)
            for i, (x1, y1, x2, y2) in enumerate(tensor.tolist(), 1):
                cell = (int((x1+x2) / (2*stride)), int((y1+y2) / (2*stride)))
                groups[cell].append(i)
            cells = {str(cell): rows for cell, rows in groups.items() if len(rows) > 1}
            issue(issues, frame, "encoder_collision" if key == "collisions" else "encoder_collision_if_flipped",
                  f"{count} потерянных рамок; {cells}; {int((target[0] == 1).sum())} занятых ячеек",
                  status="confirmed" if key == "collisions" else "conditional")


def sources_data(args, issues):
    current = read_json(BUILDER)
    historical = read_json(BASE / "inventory.json") if (BASE / "inventory.json").is_file() else {}
    saved = read_json(BASE / "build_config.json") if (BASE / "build_config.json").is_file() else {}
    records, raw_groups = {}, {}
    root = args.raw_root or (BUILDER.parent / current["raw_root"]).resolve()
    for source in current["sources"]:
        name = source["name"]
        configured = root / source["root"]
        recorded = saved.get("source_roots", {}).get(name)
        candidates = [configured]
        if recorded:
            candidates.append(type(ROOT)(recorded))
        if args.oist_root and name == "oist":
            candidates.insert(0, args.oist_root)
        raw_base = next((path for path in candidates if path.is_dir()), None)
        history = historical.get(name, {})
        folders = list(history.get("folders", {}).values())
        files = [info.get("labels", len(info.get("databases", []))) for info in folders]
        if source["format"] == "coco" and folders:
            files = [1]
        # RoboCup inventory enumerates databases only. Sidecar TXT count is absent.
        recorded_images = sum(info["images"] for info in folders) if folders else None
        recorded_files = sum(files) if folders and source["format"] != "robocup" else None
        record = dict(status="available" if raw_base else "missing_raw",
                      expected_paths=[path_text(path) for path in candidates],
                      path=path_text(raw_base), inventory_images=recorded_images,
                      inventory_label_files=recorded_files,
                      inventory_candidates=history.get("indexed_candidates"),
                      inventory_annotations=next((d["annotations"] for d in folders if "annotations" in d), None),
                      inventory_details=history.get("folders"), measured=None)
        if raw_base:
            frames, labels = scan_raw(source, raw_base, issues, LOADER, yaml)
            stats, _ = frame_metrics(frames)
            record["measured"] = volume(stats, labels, {frame.path for frame in frames},
                                        set(p for p in raw_base.rglob("*") if p.is_file())
                                        if source["format"] in {"yolo", "coco"} else
                                        set(p for folder in source.get("folders", source.get("categories", {}))
                                            for p in (raw_base / folder).rglob("*") if p.is_file()))
            raw_groups[name] = frames
        else:
            issue(issues, Frame(configured, "raw", name), "source_unavailable",
                  " | ".join(record["expected_paths"]), status="unavailable")
        records[name] = record
    return records, raw_groups


def volume(stats, labels, images, stored):
    stats = dict(stats)
    stats["label_files"] = len(labels)
    stats["label_bytes"] = sum(path.stat().st_size for path in labels)
    stats["data_bytes"] = sum(path.stat().st_size for path in labels | images)
    stats["tree_bytes"] = sum(path.stat().st_size for path in stored)
    return stats


def provenance_duplicates(frames, issues):
    result = []
    grouping = {}
    for column, method in (("original_image_id", "same_original_id"), ("group", "capture_group")):
        groups = defaultdict(list)
        for f in frames:
            if f.meta.get(column):
                groups[(f.source, f.meta[column])].append(f)
        cross = {}
        for (source, key), members in sorted(groups.items()):
            splits = defaultdict(list)
            for f in members:
                splits[f.split].append(f)
            if len(splits) > 1:
                cross[f"{source}/{key}"] = {split: len(items) for split, items in sorted(splits.items())}
                if method == "capture_group":
                    issue(issues, members[0], "capture_group_cross_split",
                          f"{key}: {cross[f'{source}/{key}']}", status="review")
            if method == "same_original_id":
                for a, b in itertools.combinations(members, 2):
                    result.append(pair(a, b, method, detail=key))
            elif len(splits) > 1:
                for a, b in itertools.combinations(sorted(splits), 2):
                    result.append(pair(splits[a][0], splits[b][0], method, status="review",
                                       detail=f"{key}: {len(splits[a])} × {len(splits[b])}"))
        grouping[method] = dict(groups=len(groups), linked_images=sum(map(len, groups.values())),
                                multiplicity=Counter(map(len, groups.values())), cross_split_groups=cross)
    return result, grouping


def archive_check(root, frames):
    path = root / "mobile_robots.v1i.yolov8.zip"
    if not path.is_file():
        return None
    local = {f.path for f in frames} | {f.label for f in frames if f.label and f.label.is_file()}
    with zipfile.ZipFile(path) as archive:
        members = {n for n in archive.namelist() if not n.endswith("/")}
        matched = divergent = absent = 0
        for file in sorted(local):
            rel = file.relative_to(root).as_posix()
            if rel not in members:
                absent += 1
            elif archive.read(rel) == file.read_bytes():
                matched += 1
            else:
                divergent += 1
        files = {f.relative_to(root).as_posix() for f in local}
        extra_pairs = sum("/images/" in n or "/labels/" in n for n in members-files)
        return dict(path=path_text(path), matching_files=matched, different_files=divergent,
                    local_only=absent, archive_only=extra_pairs, bytes=path.stat().st_size)


def revisions(base, revised, final, root):
    rows, edits = [], []
    def add(transition, change, f, others, evidence, reason=""):
        rows.append(dict(transition=transition, change=change, source=f.source,
                         image_id=f.meta["image_id"], before_split=f.split,
                         after_split="|".join(sorted({g.split for g in others})),
                         before_images=1, after_images=len(others), before_boxes=len(f.csv_boxes),
                         after_boxes=sum(len(g.csv_boxes) for g in others),
                         evidence=evidence, reason=reason))

    revision_path = REVISED / "annotation_revision.json"
    manifest = read_json(revision_path) if revision_path.is_file() else {}
    review_zip = ROOT.parent / "dataset_pre_exp15_review1.zip"
    explanations = {}
    if review_zip.is_file():
        with zipfile.ZipFile(review_zip) as archive:
            if "README_revision.md" in archive.namelist():
                notes = archive.read("README_revision.md").decode("utf-8-sig")
                explanations = dict(re.findall(r"^\| (\d{7}) \| (.+?) \|$", notes, re.MULTILINE))
    historical_hashes = {}
    for tag, folder in (("base", BASE), ("revised", REVISED), ("final", root)):
        for name in ("annotations.csv", "images.csv"):
            path = folder / name
            if path.is_file():
                historical_hashes[f"{tag}/{name}"] = sha(path.read_bytes())
    checks = {
        "previous": historical_hashes.get("base/annotations.csv") == manifest.get("annotations_sha256_previous"),
        "revised": historical_hashes.get("revised/annotations.csv") == manifest.get("annotations_sha256_new"),
        "images": historical_hashes.get("base/images.csv") == historical_hashes.get("revised/images.csv")
                  == manifest.get("images_sha256"),
    } if manifest else {}
    base_id = {f.meta["image_id"]: f for f in base if f.meta}
    revised_id = {f.meta["image_id"]: f for f in revised if f.meta}
    base_image_changes = 0
    base_label_changes = 0
    for ident in sorted(base_id.keys() & revised_id.keys()):
        f, g = base_id[ident], revised_id[ident]
        if f.file_hash != g.file_hash:
            base_image_changes += 1
            add("base_to_review1", "image_bytes_changed", f, [g], "SHA-256 файлов изображений")
        if f.label.is_file() and g.label.is_file() and f.label.read_bytes() != g.label.read_bytes():
            base_label_changes += 1
        if f.csv_boxes != g.csv_boxes:
            edits.append((f, g))
            add("base_to_review1", "annotations_revised", f, [g],
                "CSV xyxy и YOLO; " + path_text(revision_path)
                + ("; " + path_text(review_zip) + " / README_revision.md" if ident in explanations else ""),
                explanations.get(ident, "сохранённая редакция разметки"))
    linked = defaultdict(list)
    for f in final:
        if f.meta.get("original_image_id"):
            linked[f.meta["original_image_id"]].append(f)
    mismatched = 0
    for ident, f in sorted(base_id.items()):
        entries = linked.get(ident, [])
        if any((g.source, g.meta.get("group")) != (f.source, f.meta.get("group")) for g in entries):
            mismatched += 1
            continue
        add("base_to_final", "absent_from_final" if not entries else
            ("three_export_files" if len(entries) == 3 else "linked_export_files"), f, entries,
            "images.csv: image_id → original_image_id; сверены source и group",
            "" if entries else "причина отсутствия в экспорте не зафиксирована")
        if any(g.split != f.split for g in entries):
            add("base_to_final", "split_changed", f, entries, "images.csv: split")
    stats = dict(metadata_sha256=historical_hashes, revision_manifest_checks=checks,
                 changed_label_files=base_label_changes, changed_image_files=base_image_changes,
                 unmatched_final_originals=sorted(linked.keys()-base_id.keys()), provenance_mismatches=mismatched,
                 absent_sources=Counter(base_id[k].source for k in base_id.keys()-linked.keys()),
                 split_transitions=Counter(f"{base_id[k].split} → {g.split}"
                                           for k in sorted(linked.keys() & base_id.keys())
                                           for g in [linked[k][0]]),
                 multiple_final_splits=sum(len({g.split for g in group}) > 1 for group in linked.values()))
    review_manifest = OLD_AUDIT / "dataset_audit_manifest.json"
    if review_manifest.is_file():
        review_hash = read_json(review_manifest)["metadata_sha256"]
        stats["historical_review_manifest_matches"] = {
            k: v == historical_hashes.get(f"base/{k}") for k, v in review_hash.items()}
    return rows, edits, stats


def archived_stage(temp, issues, base, changes):
    rar = BASE.with_suffix(".rar")
    if not rar.is_file():
        return None, []
    program_files = os.environ.get("ProgramFiles", "C:/Program Files")
    exe = shutil.which("UnRAR") or os.path.join(program_files, "WinRAR", "UnRAR.exe")
    try:
        listing = subprocess.run([exe, "lb", str(rar)], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return dict(path=path_text(rar), status="unrar_unavailable"), []
    prefix = BASE.name + "/"
    files = listing.stdout.decode("ascii", errors="replace").replace(chr(92), "/").splitlines()
    safe = re.compile(re.escape(prefix)
                      + r"(?:[a-zA-Z0-9_.-]+/)*[a-zA-Z0-9_.-]+/?$")
    if any((name != BASE.name and not safe.fullmatch(name)) or ".." in name.split("/")
           for name in files):
        return dict(path=path_text(rar), status="archive_layout_unexpected"), []
    try:
        subprocess.run([exe, "x", "-o-", "-inul", str(rar), str(temp)+os.sep],
                       check=True, capture_output=True)
    except subprocess.CalledProcessError:
        return dict(path=path_text(rar), status="archive_read_error"), []
    folder = temp / BASE.name
    log = []
    frames, labels, _ = scan_prepared(folder, "archived", log, 320, 8)
    for row in log:
        for column in ("image", "annotation", "evidence"):
            if row[column]:
                row[column] = path_text(rar) + " / " + os.path.relpath(ROOT / row[column], folder).replace(chr(92), "/")
        issues.append(row)
    annotation = folder / "annotations.csv"
    metadata_matches = (folder / "images.csv").read_bytes() == (BASE / "images.csv").read_bytes()
    stats = volume(frame_metrics(frames)[0], set.union(set(), *labels.values()), {f.path for f in frames},
                   {p for p in folder.rglob("*") if p.is_file()})
    info = dict(path=path_text(rar), status="measured", archive_bytes=rar.stat().st_size,
                images_csv_identical=metadata_matches, stats=stats,
                annotations_sha256=sha(annotation.read_bytes()))
    source = {f.meta["image_id"]: f for f in frames if f.meta}
    pairs = []
    aug_path = BASE / "augmentations.csv"
    augmentation = {row["image_id"]: row for row in read_csv(aug_path)} if aug_path.is_file() else {}
    for frame in base:
        ident = frame.meta.get("image_id")
        if not metadata_matches or ident not in source:
            continue
        prior = source[ident]
        aug = augmentation.get(ident)
        if aug:
            pairs.append((prior, frame, aug))
        changes.append(dict(transition="archive_320_to_base", change="augmentation_logged" if aug else "size_changed",
                            source=frame.source, image_id=ident, before_split=prior.split, after_split=frame.split,
                            before_images=1, after_images=1, before_boxes=len(prior.csv_boxes),
                            after_boxes=len(frame.csv_boxes),
                            evidence=f"{path_text(rar)} / images.csv; " +
                            (path_text(aug_path) if aug else "декодированные размеры"),
                            reason=(f'угол {aug["angle_degrees"]}°; отражение {aug["horizontal_flip"]}'
                                    if aug else "")))
    info["frames_linked"] = len(frames) if metadata_matches else 0
    info["augmentation_logged"] = len(pairs)
    return info, pairs


def import_history(issues, comparison):
    statistics_path = BASE / "statistics.json"
    statistics = read_json(statistics_path) if statistics_path.is_file() else {}
    issue_path = BASE / "issues.csv"
    codes = defaultdict(Counter)
    if issue_path.is_file():
        for row in read_csv(issue_path):
            source, code = row["source"], row["code"]
            codes[source][code] += 1
            issues.append(dict(version="base_build_log", source=source, split="", image=row["image"],
                               annotation="", code=code, status="historical", detail=row["detail"],
                               related=row["related"], evidence=path_text(issue_path)))
    if all(comparison.get("historical_review_manifest_matches", {}).get(k) for k in ("images.csv", "annotations.csv")):
        path = OLD_AUDIT / "label_review.csv"
        if path.is_file():
            for row in read_csv(path):
                issue(issues, Frame(BASE / row["image_path"], "base_review", row["source"], row["split"],
                                    label=BASE / row["label_path"]), row["reason"],
                      json_detail(row), status="review", evidence=path_text(path))
    sampling = {}
    for name, buckets in statistics.get("sampling", {}).items():
        available = sum(row["available"] for row in buckets.values())
        selected = sum(row["selected"] for row in buckets.values())
        attempted = statistics.get("attempted", {}).get(name)
        sampling[name] = dict(indexed=available, selected=selected, attempted=attempted,
                              attempted_rejected=attempted-selected if attempted is not None else None,
                              unattempted=available-attempted if attempted is not None else None,
                              journal_codes=codes[name], buckets=buckets)
    return sampling


def json_detail(row):
    return " | ".join(f"{key}={row[key]}" for key in
                      ("priority", "agreement_iou", "decision", "notes", "exp11_boxes", "exp14_boxes")
                      if row.get(key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=type(ROOT), default=FINAL)
    parser.add_argument("--raw-root", type=type(ROOT))
    parser.add_argument("--oist-root", type=type(ROOT))
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    for key in ("raw_root", "oist_root"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    if min(args.image_size, args.stride) <= 0 or args.image_size % args.stride:
        parser.error("image-size and stride must be positive; image-size must be divisible by stride")
    issues = []
    print("Сканирование итогового набора", flush=True)
    final, final_labels, csv_objects = scan_prepared(args.dataset, "final", issues, args.image_size, args.stride)
    print("Проверка сохранённых версий и исходных каталогов", flush=True)
    history = {}
    history_labels = {}
    for tag, path in (("base", BASE), ("revised", REVISED)):
        if path.is_dir():
            history[tag], history_labels[tag], _ = scan_prepared(path, tag, issues, args.image_size, args.stride)
    records, raw = sources_data(args, issues)
    changes, edits, comparison = revisions(history.get("base", []), history.get("revised", []), final, args.dataset)
    sampling = import_history(issues, comparison)
    print("Поиск дубликатов", flush=True)
    duplicates = duplicate_scan(final) + duplicate_scan(history.get("base", []))
    if raw:
        duplicates += duplicate_scan(list(itertools.chain.from_iterable(raw.values())))
    provenance, groups = provenance_duplicates(final, issues)
    duplicates.extend(provenance)
    split_stats = {}
    for split in SPLITS:
        data = [f for f in final if f.split == split]
        paths = {f.path for f in data}
        labels = final_labels[split]
        split_stats[split] = volume(frame_metrics(data)[0], labels, paths, paths | labels)
    version_stats = {}
    for tag, data in {"final": final, **history}.items():
        root = {"final": args.dataset, "base": BASE, "revised": REVISED}[tag]
        label_files = set.union(set(), *({"final": final_labels, **history_labels}[tag].values()))
        version_stats[tag] = volume(frame_metrics(data)[0], label_files, {f.path for f in data},
                                    {p for p in root.rglob("*") if p.is_file()})
    final_sources = {name: frame_metrics([f for f in final if f.source == name])[0]
                     for name in sorted(set(records) | {f.source for f in final})}
    base_sources = {name: frame_metrics([f for f in history.get("base", []) if f.source == name])[0]
                    for name in records}
    report = dict(root=path_text(args.dataset), image_size=args.image_size, stride=args.stride,
                  grid=args.image_size // args.stride, sources=records, versions=version_stats,
                  splits=split_stats, csv_objects=csv_objects, final_sources=final_sources,
                  base_sources=base_sources, provenance=groups, comparison=comparison,
                  sampling=sampling, archive=archive_check(args.dataset, final))
    with tempfile.TemporaryDirectory(prefix="dataset_audit_archive_") as temp:
        archive_320, historical_augmentations = archived_stage(type(ROOT)(temp), issues,
                                                               history.get("base", []), changes)
        report["archive_320"] = archive_320
        if archive_320 and archive_320["status"] == "measured":
            report["versions"]["archived"] = archive_320["stats"]
        write_csv("issues.csv", ISSUE_FIELDS, issues)
        write_csv("manual_review.csv", ISSUE_FIELDS, [row for row in issues if row["status"] in
                                                       {"review", "conditional"}])
        write_csv("duplicates.csv", DUP_FIELDS, duplicates)
        write_csv("changes.csv", CHANGE_FIELDS, changes)
        print("Подготовка графиков и иллюстраций", flush=True)
        report["examples"] = render(report, final, history.get("base", []), raw, edits, issues, duplicates,
                                    historical_augmentations)
    save_reports(report, issues, duplicates)
    print((OUT / "terminal_summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
