import csv
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from random import Random
from types import SimpleNamespace

from PIL import Image, ImageDraw

from build import Selection, build, sampling_buckets, shuffle_bucket
from imaging import export_label, inspect_image, letterbox, read_yolo
from sources import Candidate, discover_coco, discover_yolo, read_database
from splitting import Group, exact_assignment, split_groups


THRESHOLDS = {"phash_distance": 5, "mean_rgb_difference": 4.0, "box_iou": 0.8}


class BuilderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_letterbox_and_class_filter(self):
        path = self.root / "example.txt"
        path.write_text("3 0.5 0.5 0.5 0.5\n7 0.5 0.5 0.1 0.1\n", encoding="ascii")
        boxes = read_yolo(path, {3}, (640, 480))
        canvas, mapped = letterbox(Image.new("RGB", (640, 480)), boxes, 320)
        self.assertEqual(canvas.size, (320, 320))
        self.assertEqual(canvas.getpixel((0, 0)), (114, 114, 114))
        self.assertEqual(mapped, [(80, 100, 240, 220)])
        self.assertEqual(export_label(mapped, 320), "0 0.5000000000 0.5000000000 0.5000000000 0.3750000000\n")
        path.write_text("3 0.1 0.5 0.5 0.5\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "extends outside"):
            read_yolo(path, {3}, (640, 480))

    def test_read_only_yala_and_deeplabel(self):
        schemas = {
            "yala": """
                CREATE TABLE Images (Id, Path);
                CREATE TABLE Classes (Id, Name);
                CREATE TABLE Annotations (Id, ImageId, ClassId, Tlx, Tly, Width, Height);
                INSERT INTO Annotations VALUES (1, 1, 4, 10, 20, 30, 40);
                INSERT INTO Annotations VALUES (2, 1, 5, 0, 0, 2, 2);
            """,
            "lbldb": """
                CREATE TABLE Images (Image_Id, Path);
                CREATE TABLE Classes (Class_Id, Name);
                CREATE TABLE Labels (Label_Id, Image_Id, Class_Id, X, Y, Width, Height);
                INSERT INTO Labels VALUES (1, 1, 4, 10, 20, 30, 40);
                INSERT INTO Labels VALUES (2, 1, 5, 0, 0, 2, 2);
            """,
        }
        for extension, schema in schemas.items():
            path = self.root / f"series.{extension}"
            with sqlite3.connect(path) as database:
                database.executescript(schema)
                database.execute("INSERT INTO Images VALUES (?, ?)", (1, r"..\Capture\frame2.jpg"))
                database.execute("INSERT INTO Classes VALUES (4, 'robot'), (5, 'ballon')")
            database.close()
            content = path.read_bytes()
            self.assertEqual(read_database(path, {"robot"}), {("capture", "frame2.jpg"): [(10, 20, 30, 40)]})
            self.assertEqual(path.read_bytes(), content)

    def test_natural_parts_and_no_replacement(self):
        source = {"name": "example", "classes": [0], "parts": 2, "quota": 4}
        (self.root / "images").mkdir()
        (self.root / "labels").mkdir()
        for index in (10, 2, 20, 1, 3, 11):
            (self.root / "images" / f"frame{index}.png").touch()
            (self.root / "labels" / f"frame{index}.txt").touch()
        candidates = discover_yolo(self.root, source, [], {})
        self.assertEqual([item.image.stem for item in candidates][:3], ["frame1", "frame2", "frame3"])
        first, second = sampling_buckets(source, candidates)
        self.assertEqual((first[1], second[1]), (2, 2))
        self.assertEqual([item.image.stem for item in second[2]], ["frame10", "frame11", "frame20"])
        chosen = shuffle_bucket(first[2], "random", Random(42))
        self.assertEqual(chosen, shuffle_bucket(first[2], "random", Random(42)))
        self.assertEqual(len(set(chosen)), len(chosen))

    def test_coco_filters_categories_and_checks_image_dimensions(self):
        image_dir = self.root / "images"
        image_dir.mkdir()
        Image.new("RGB", (80, 60)).save(image_dir / "capture.png")
        annotation = self.root / "labels.json"
        data = {
            "categories": [{"id": 9, "name": "robot-front"}, {"id": 1, "name": "puck"}],
            "images": [{"id": 17, "file_name": "capture.png", "width": 80, "height": 60}],
            "annotations": [
                {"id": 0, "image_id": 17, "category_id": 1, "bbox": [3, 5, 6, 8]},
                {"id": 1, "image_id": 17, "category_id": 9, "bbox": [11, 12, 14, 17]},
            ],
        }
        source = {"name": "oist", "annotation": annotation.name, "classes": ["robot-front"]}
        annotation.write_text(json.dumps(data), encoding="utf-8")
        candidate, = discover_coco(self.root, source, [], {})
        self.assertEqual(inspect_image(candidate).boxes, ((11, 12, 25, 29),))
        data["images"][0]["height"] = 61
        annotation.write_text(json.dumps(data), encoding="utf-8")
        candidate, = discover_coco(self.root, source, [], {})
        with self.assertRaisesRegex(ValueError, "differs from image"):
            inspect_image(candidate)

    def test_deduplication_and_group_link(self):
        scene = Image.new("RGB", (64, 64), (35, 40, 45))
        ImageDraw.Draw(scene).rectangle((12, 12, 40, 34), fill=(200, 200, 200))
        first, second, exact = (self.root / name for name in ("first.png", "second.png", "exact.png"))
        scene.save(first)
        scene.putpixel((1, 1), (36, 41, 46))
        scene.save(second)
        exact.write_bytes(first.read_bytes())
        selection = Selection({"all"}, THRESHOLDS, [])
        self.assertTrue(selection.add(Candidate("all", first, None, "negative", "a"), "1"))
        self.assertTrue(selection.add(Candidate("all", second, None, "negative", "b"), "1"))
        self.assertFalse(selection.add(Candidate("other", exact, None, "negative", "c"), "1"))
        self.assertEqual([issue["code"] for issue in selection.issues], ["similar_kept", "same_file_sha256"])
        mapping, _ = split_groups(selection.items, selection.group_links, {"all": "train"},
                                  {"train": 10, "val": 1, "test": 1}, 42)
        self.assertEqual(mapping[0], mapping[1])

    def test_exact_fallback_packs_whole_groups(self):
        groups = [Group(str(size), list(range(size)), {}, None) for size in (6, 5, 4, 3)]
        targets = {"train": 7, "val": 6, "test": 5}
        assigned = exact_assignment(groups, targets, {"6": "train"})
        self.assertEqual(assigned, {"3": "train", "4": "train", "5": "test", "6": "val"})
        with self.assertRaisesRegex(ValueError, "whole capture groups"):
            exact_assignment(groups, {"train": 14, "val": 2, "test": 2}, {})

    def test_complete_build_is_reproducible(self):
        raw = self.root / "raw"
        img = raw / "positive" / "images"
        labels = raw / "positive" / "labels"
        backgrounds = raw / "backgrounds" / "Background"
        for folder in (img, labels, backgrounds):
            folder.mkdir(parents=True)
        for index in range(20):
            Image.new("RGB", (64, 48), (index * 10, 50, 80)).save(img / f"frame{index}.png")
            (labels / f"frame{index}.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="ascii")
            Image.new("RGB", (64, 48), (index * 10, 50, 100)).save(backgrounds / f"{index}.png")
        (labels / "frame19.txt").write_text("1 0.1 0.5 1.0 0.5\n", encoding="ascii")
        config = self.root / "config.json"
        config.write_text(json.dumps({
            "raw_root": "raw", "seed": 42, "image_size": 32, "jpeg_quality": 95,
            "split_weights": {"train": 70, "val": 20, "test": 10}, "preview_per_source_split": 1,
            "duplicates": {**THRESHOLDS, "mean_rgb_difference": 0},
            "sources": [
                {"name": "positive", "root": "positive", "format": "yolo", "classes": [1], "quota": 7},
                {"name": "negative", "root": "backgrounds", "format": "negative",
                 "exclude_classes": ["robot"], "categories": {"Background": 3}},
            ],
            "profiles": {"table": {}},
        }), encoding="utf-8")
        original = {path: path.read_bytes() for path in raw.rglob("*") if path.is_file()}
        one, two = self.root / "one", self.root / "two"
        statistics = build(config, "table", one)
        self.assertEqual(statistics["targets"], {"train": 7, "val": 2, "test": 1})
        self.assertEqual(statistics["objects"], 7)
        self.assertEqual(statistics["issue_counts"], {"invalid_frame": 1})
        self.assertEqual(statistics, build(config, "table", two))
        self.assertEqual((one / "images.csv").read_bytes(), (two / "images.csv").read_bytes())
        with (one / "images.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                frame = one / row["path"]
                label = one / row["label_path"]
                self.assertEqual((label.read_bytes() == b""), row["source"] == "negative")
                self.assertEqual(frame.read_bytes(), (two / row["path"]).read_bytes())
        self.assertEqual(original, {path: path.read_bytes() for path in raw.rglob("*") if path.is_file()})
        with self.assertRaises(FileExistsError):
            build(config, "table", one)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            build(config, "table", raw / "output")


if __name__ == "__main__":
    unittest.main()
