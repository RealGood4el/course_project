"""Russian-language figures and reproducible example sheets."""
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from imaging import letterbox
from inventory import NAMES, OUT, SPLITS, path_text
from src.transform import augment, to_tensor
import torch

BLUE, TEAL, ORANGE, GRAY = "#285a9b", "#147d73", "#ad5921", "#606e80"
BG = "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.labelsize": 10, "figure.facecolor": BG, "axes.facecolor": BG,
    "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "path", "svg.hashsalt": "dataset-audit",
    "savefig.facecolor": BG, "axes.axisbelow": True,
    "grid.alpha": .22, "text.color": "#17283c", "axes.labelcolor": "#17283c",
})

PLOT_TITLES = [
    "Количество изображений по исходным источникам",
    "Количество объектов по исходным источникам",
    "Распределение разрешений изображений",
    "Количество объектов на изображение",
    "Относительная площадь ограничивающих рамок",
    "Ширина, высота и соотношение сторон рамок",
    "Положительные и отрицательные изображения",
    "Состав итогового набора по источникам",
    "Распределение по выборкам",
    "Сопоставление исходных и итогового наборов",
]


def figure(title, subtitle="", *, size=(9.4, 5.2), n=1):
    fig, axes = plt.subplots(1, n, figsize=size, layout="constrained", squeeze=False)
    fig.suptitle(title + ("\n" + subtitle if subtitle else ""), fontsize=14)
    return fig, list(axes[0])


def save_plot(fig, index):
    name = OUT / "plots" / f"{index:02d}"
    fig.savefig(name.with_suffix(".png"), dpi=300)
    fig.savefig(name.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


def note(ax, text):
    ax.text(.5, .5, text, transform=ax.transAxes, ha="center", va="center",
            color=GRAY, linespacing=1.5)
    ax.set_axis_off()


def horizontal(ax, names, values, label, colors=BLUE, annotations=None):
    plot = ax.barh(range(len(names)), [0 if v is None else v for v in values], color=colors)
    ax.set(yticks=range(len(names)), yticklabels=names, xlabel=label)
    ax.invert_yaxis()
    ax.grid(axis="x")
    if any(v is not None and v > 0 for v in values):
        ax.set_xlim(0, max(v for v in values if v is not None) * 1.24)
    else:
        ax.set_xlim(0, 1)
    labels = annotations or ["н/д" if value is None else f"{value:,}".replace(",", " ") for value in values]
    ax.bar_label(plot, labels=labels, padding=4, fontsize=9)


def rectangles(frames):
    widths, heights, ratios = [], [], []
    for frame in frames:
        if not frame.size:
            continue
        w, h = frame.size
        for _, x1, y1, x2, y2 in frame.boxes:
            widths.append((x2-x1)/w*100)
            heights.append((y2-y1)/h*100)
            ratios.append((x2-x1)/(y2-y1))
    return np.array(widths), np.array(heights), np.array(ratios)


def draw_plots(report, final, base, raw):
    sources = report["sources"]
    names = [NAMES.get(key, key) for key in sources]
    origin = [f for batch in raw.values() for f in batch]
    combined = [("Исходники на диске", origin, ORANGE), ("Сборка 640 × 640", base, GRAY),
                ("Итоговый набор", final, BLUE)]
    for index in (1, 2):
        figures, (ax,) = figure(PLOT_TITLES[index-1], (
            "Серый цвет обозначает историческую инвентаризацию" if index == 1
            else "Данные на диске и число аннотаций из журнала OIST"))
        key = "images" if index == 1 else "objects"
        remembered = "inventory_images" if index == 1 else "inventory_annotations"
        values = [row["measured"][key] if row["measured"] is not None else row[remembered]
                  for row in sources.values()]
        colors = [BLUE if row["measured"] is not None else GRAY for row in sources.values()]
        horizontal(ax, names, values, "Изображения, шт." if index == 1 else "Объекты, шт.", colors)
        save_plot(figures, index)

    fig, (a, b) = figure(PLOT_TITLES[2], size=(11, 5.1), n=2)
    a.set_title("Фактические размеры файлов")
    for title, frames, color in combined:
        values = Counter(f.size for f in frames if f.size)
        if values:
            a.scatter([x[0] for x in values], [x[1] for x in values],
                      s=[35 + 18*np.log1p(count) for count in values.values()],
                      color=color, alpha=.7, label=title)
    a.set(xlabel="Ширина, пикс.", ylabel="Высота, пикс.")
    a.grid()
    a.legend(loc="best", fontsize=8)
    b.set_title("Исходные размеры отобранных кадров")
    dimensions = Counter((int(f.meta["original_width"]), int(f.meta["original_height"]))
                         for f in base if f.meta.get("original_width") and f.meta.get("original_height"))
    if dimensions:
        b.scatter([x[0] for x in dimensions], [x[1] for x in dimensions],
                  s=[25+13*np.log1p(count) for count in dimensions.values()], c=TEAL, alpha=.7)
        b.set(xlabel="Ширина, пикс.", ylabel="Высота, пикс.")
        b.grid()
    else:
        note(b, "Нет сохранённых исходных размеров")
    save_plot(fig, 3)

    fig, (ax,) = figure(PLOT_TITLES[3], "Кадры с корректной разметкой, включая пустую")
    for title, frames, color in combined:
        counts = Counter(len(f.boxes) for f in frames if f.state in {"positive", "negative"})
        if counts:
            ax.step(sorted(counts), [counts[i] for i in sorted(counts)], where="mid", label=title, color=color)
            ax.scatter(sorted(counts), [counts[i] for i in sorted(counts)], color=color, s=12)
    ax.set(xlabel="Объекты на изображении, шт.", ylabel="Изображения, шт.", yscale="log")
    ax.grid()
    ax.legend()
    save_plot(fig, 4)

    fig, (ax,) = figure(PLOT_TITLES[4], "Площадь рамки относительно площади изображения")
    geometry = [(title, *rectangles(frames), color) for title, frames, color in combined]
    areas = [w*h/100 for _, w, h, _, _ in geometry if len(w)]
    if areas:
        lo = min(a.min() for a in areas)
        hi = max(a.max() for a in areas)
        bins = np.geomspace(lo*.99, hi*1.01, 24)
        for label, w, h, _, color in geometry:
            if len(w):
                ax.hist(w*h/100, bins=bins, histtype="step", lw=1.7, color=color, label=label)
        ax.set(xscale="log", xlabel="Площадь рамки, %", ylabel="Количество рамок, шт.")
        ax.grid()
        ax.legend()
    else:
        note(ax, "Нет рамок для измерения площади")
    save_plot(fig, 5)

    fig, (a, b) = figure(PLOT_TITLES[5], size=(11.2, 5.1), n=2)
    for label, w, h, ratios, color in geometry:
        if len(w):
            a.scatter(w, h, s=10, alpha=.23, color=color, label=label)
            b.plot(np.sort(ratios), np.arange(1, len(ratios)+1) / len(ratios)*100,
                   color=color, label=label)
    a.set(xlabel="Ширина от ширины кадра, %", ylabel="Высота от высоты кадра, %")
    b.set(xlabel="Отношение ширины рамки к высоте",
          ylabel="Накопленная доля рамок, %", xscale="log")
    a.grid()
    b.grid()
    a.legend(fontsize=8, loc="best")
    save_plot(fig, 6)

    fig, (ax,) = figure(PLOT_TITLES[6], "Фоновые кадры подтверждаются пустой разметкой")
    version_names = [name for name in ("base", "revised", "final") if name in report["versions"]]
    if origin:
        version_names.insert(0, "raw")
    versions = {**report["versions"], "raw": {
        "positive_images": sum(f.state == "positive" for f in origin),
        "negative_images": sum(f.state == "negative" for f in origin),
        "images_missing_labels": sum(f.state == "missing" for f in origin),
        "images_invalid_labels": sum(f.state == "invalid" for f in origin),
    }}
    bottom = np.zeros(len(version_names))
    for key, title, color in (("positive_images", "С объектами", BLUE), ("negative_images", "Пустая", TEAL),
                              ("images_missing_labels", "Отсутствует", ORANGE),
                              ("images_invalid_labels", "Некорректная", GRAY)):
        values = [versions[k][key] for k in version_names]
        bars = ax.bar(range(len(values)), values, bottom=bottom, color=color, label=title)
        ax.bar_label(bars, labels=[str(v) if v else "" for v in values], label_type="center", color="white")
        bottom += values
    ax.set(xticks=range(len(version_names)),
           xticklabels=[NAMES.get(k, "Доступные исходники") for k in version_names],
           ylabel="Изображения, шт.")
    ax.legend(fontsize=8)
    ax.grid(axis="y")
    save_plot(fig, 7)

    fig, (ax,) = figure(PLOT_TITLES[7])
    order = list(report["final_sources"])
    total = max(1, len(final))
    values = [report["final_sources"][k]["images"] for k in order]
    horizontal(ax, [NAMES.get(k, k) for k in order], values, "Изображения, шт.", BLUE,
               [f"{v} ({v/total*100:.1f} %)".replace(".", ",") for v in values])
    save_plot(fig, 8)

    fig, (ax,) = figure(PLOT_TITLES[8], size=(9, 5.2))
    loc = np.arange(len(SPLITS))
    for offset, key, title, color in ((-.18, "images", "Изображения", BLUE),
                                      (.18, "objects", "Объекты", TEAL)):
        bars = ax.bar(loc+offset, [report["splits"][s][key] for s in SPLITS],
                      width=.35, label=title, color=color)
        ax.bar_label(bars, padding=3)
    ax.set(xticks=loc, xticklabels=[NAMES[s] for s in SPLITS], ylabel="Количество, шт.")
    ax.set_ylim(top=ax.get_ylim()[1]*1.12)
    ax.grid(axis="y")
    ax.legend()
    save_plot(fig, 9)

    fig, (a, b) = figure(PLOT_TITLES[9], "Инвентаризация, сборка и итоговый экспорт",
                         size=(12, 6), n=2)
    a.set_title("Изображения по источникам, шт. (лог. шкала)")
    b.set_title("Размеченные объекты по источникам, шт.")
    loc = np.arange(len(names))
    for offset, title, data, color in ((-.23, "Исходники", sources, ORANGE),
                                       (0, "Сборка 640 × 640", report["base_sources"], GRAY),
                                       (.23, "Итоговый набор", report["final_sources"], BLUE)):
        img, obj = [], []
        for key in sources:
            record = data[key]
            if data is sources:
                measured = record["measured"]
                img.append(measured["images"] if measured is not None else record["inventory_images"])
                obj.append(measured["objects"] if measured is not None else record["inventory_annotations"])
            else:
                img.append(record["images"])
                obj.append(record["objects"])
        for axis, values in ((a, img), (b, obj)):
            known = np.array([v is not None for v in values])
            heights = [v if v is not None else 0 for v in values]
            axis.barh((loc+offset)[known], np.array(heights)[known], height=.21, label=title, color=color)
            if axis is b:
                for i in loc[~known]:
                    axis.text(0, i+offset, "н/д", va="center", fontsize=7, color=color)
    for ax in (a, b):
        ax.set(yticks=loc, yticklabels=names, xlabel="Количество, шт.")
        ax.invert_yaxis()
        ax.grid(axis="x")
    a.set_xscale("symlog", linthresh=10)
    a.legend(fontsize=8, loc="lower right")
    save_plot(fig, 10)


def open_rgb(frame):
    with Image.open(frame.path) as opened:
        return opened.convert("RGB")


def annotated(image, boxes, color="#00f1ae"):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    thickness = max(2, round(min(image.size)/140))
    for box in boxes:
        x1, y1, x2, y2 = box
        if x1 <= x2 and y1 <= y2:
            draw.rectangle((x1, y1, x2, y2), outline=color, width=thickness)
    return result


def sheet(filename, title, panels, columns=3):
    if not panels:
        return
    rows = (len(panels)+columns-1)//columns
    fig, grid = plt.subplots(rows, columns, figsize=(3.55*columns, 3.6*rows+.35),
                             layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=14)
    for ax in grid.flat:
        ax.set_axis_off()
    for ax, (image, label) in zip(grid.flat, panels):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(label, fontsize=9)
    fig.savefig(OUT / "examples" / f"{filename}.png", dpi=300)
    plt.close(fig)


def annotated_frame(frame):
    return annotated(open_rgb(frame), [box[1:] for box in frame.boxes])


def render(report, final, base, raw, edits, issues, duplicates, historical_augmentations):
    (OUT / "plots").mkdir(exist_ok=True)
    (OUT / "examples").mkdir(exist_ok=True)
    draw_plots(report, final, base, raw)
    base_by_source = defaultdict(list)
    for frame in base:
        if frame.size:
            base_by_source[frame.source].append(frame)
    selected, sheets = {}, []
    for source in report["sources"]:
        actual = [f for f in raw.get(source, []) if f.size and f.state != "missing"]
        available = actual or base_by_source[source]
        if not available:
            continue
        candidates = sorted(available, key=lambda f: (not bool(f.boxes), f.path))
        if source == "negative":
            candidates = [f for f in candidates if f.state == "negative"
                          or f.meta.get("confirmed_target_background")]
        if not candidates:
            continue
        frames = candidates[:3]
        context = "Исходные файлы" if actual else "Кадры из сохранённой сборки 640 × 640"
        items = []
        for f in frames:
            caption = f"{f.path.stem[:28]}\n{f.size[0]} × {f.size[1]} пикс."
            items.append((open_rgb(f), caption))
        items += [(annotated_frame(f), f"Разметка: {len(f.boxes)} рамок") for f in frames]
        sheet(f"source_{source}", f"{NAMES[source]} · {context}", items, columns=len(frames))
        selected[source] = dict(origin=context, images=[path_text(f.path) for f in frames])
    for old, new in edits:
        name = f"revision_{old.meta['image_id']}"
        sheet(name, "Сохранённое исправление разметки",
              [(annotated_frame(old), f"До исправления · {len(old.boxes)} рамок"),
               (annotated_frame(new), f"После исправления · {len(new.boxes)} рамок")], columns=2)
        sheets.append(name)
    if historical_augmentations:
        panels = []
        for flipped in ("0", "1"):
            item = next((entry for entry in historical_augmentations
                         if entry[2]["horizontal_flip"] == flipped and entry[0].boxes
                         and entry[0].size and entry[1].size), None)
            if item:
                before, after, row = item
                panels += [(annotated_frame(before), f"{row['image_id']} · архив 320 × 320"),
                           (annotated_frame(after), f"Сборка 640 × 640 · поворот {row['angle_degrees']}°\n"
                            + ("С отражением" if flipped == "1" else "Без отражения"))]
        if panels:
            sheet("historical_augmentation", "Кадры до и после сохранённого этапа аугментации",
                  panels, columns=2)
            sheets.append("historical_augmentation")
    final_by_path = {path_text(f.path): f for f in final}
    collisions = [f for f in final if f.collisions and f.size][:3]
    if collisions:
        panels = []
        for f in collisions:
            image = annotated(open_rgb(f), [box[1:] for box in f.csv_boxes])
            cells = Counter((int((x1+x2)/(2*report["stride"])), int((y1+y2)/(2*report["stride"])))
                            for _, x1, y1, x2, y2 in f.csv_boxes)
            draw = ImageDraw.Draw(image)
            stride = report["stride"]
            for (ix, iy), count in cells.items():
                if count > 1:
                    draw.rectangle((ix*stride, iy*stride, (ix+1)*stride, (iy+1)*stride),
                                   fill="#ff4161")
            panels.append((image, f"{f.meta['image_id'][:14]} · {NAMES[f.split]}\nКоллизии: {f.collisions}"))
        sheet("encoder_collisions", "Примеры коллизий в целевом тензоре", panels)
        sheets.append("encoder_collisions")
    error_panels, seen_errors = [], set()
    for entry in issues:
        if entry["version"] != "final" or entry["status"] != "confirmed":
            continue
        if not re.search(r"duplicate_row|nonpositive_area|out_of_bounds|invalid_class|yolo_csv_mismatch",
                         entry["code"]):
            continue
        frame = final_by_path.get(entry["image"])
        if frame and frame.size and frame.path not in seen_errors:
            seen_errors.add(frame.path)
            image = annotated_frame(frame)
            repeated = Counter(frame.boxes)
            image = annotated(image, [box[1:] for box, count in repeated.items() if count > 1], "#ff4161")
            error_panels.append((image, f"{frame.meta.get('image_id','')[:14]}\n"
                                 + {"yolo_csv_mismatch": "Различие YOLO и CSV",
                                    "yolo_duplicate_row": "Повтор строки YOLO",
                                    "csv_duplicate_row": "Повтор строки CSV"}.get(
                                     entry["code"], "Нарушение формата или геометрии")))
        if len(error_panels) == 3:
            break
    if error_panels:
        sheet("current_annotation_issues", "Выявленные нарушения разметки в итоговом наборе",
              error_panels, columns=len(error_panels))
        sheets.append("current_annotation_issues")

    matched = defaultdict(list)
    for frame in final:
        if frame.size:
            matched[frame.meta.get("original_image_id")].append(frame)
    example = next((f for f in base if f.source == "custom" and
                    len(matched[f.meta.get("image_id")]) == 3 and f.boxes), None)
    if example is not None:
        panels = [(annotated_frame(example), "Сборка · 640 × 640")]
        panels += [(annotated_frame(f), f"Экспорт {i} · {f.size[0]} × {f.size[1]}")
                   for i, f in enumerate(matched[example.meta["image_id"]], 1)]
        sheet("roboflow_export", "Кадр из сборки и три сохранённых варианта Roboflow", panels, columns=4)
        sheets.append("roboflow_export")
    example = next((f for f in (raw.get("robocup_msl", []) + base) if f.size and f.boxes
                    and f.size[0] != f.size[1]), None) or next((f for f in base if f.size and f.boxes), None)
    if example:
        image = open_rgb(example)
        before = [box[1:] for box in example.boxes]
        after_image, after_boxes = letterbox(image, before, size=report["image_size"])
        tensor = to_tensor(after_image)
        sheet("preprocessing", "Преобразование RGB и letterbox с пересчётом рамок",
              [(annotated(image, before), f"Вход · {image.width} × {image.height}"),
               (annotated(after_image, after_boxes),
                f"{after_image.width} × {after_image.height} · тензор {list(tensor.shape)}\n"
                f"Значения [{tensor.min():.3f}, {tensor.max():.3f}]")], columns=2)
        sheets.append("preprocessing")
    frame = next((f for f in final if f.size and f.boxes and f.split == "train"), None)
    if frame:
        image = open_rgb(frame)
        boxes = torch.tensor([box[1:] for box in frame.csv_boxes], dtype=torch.float32).reshape(-1, 4)
        panels = [(annotated(image, boxes.tolist()), "Вход · исходная яркость")]
        modes = set()
        for seed in range(100):
            torch.manual_seed(seed)
            flip, bright = (torch.rand(()).item() < .5 for _ in range(2))
            if not (flip or bright) or (flip, bright) in modes:
                continue
            factor = .8+.4*torch.rand(()).item() if bright else 1
            torch.manual_seed(seed)
            result, mapped = augment(image, boxes)
            title = ("Отражение и яркость" if flip and bright else "Отражение" if flip else "Яркость")
            panels.append((annotated(result, mapped.tolist()), f"{title}\nseed={seed}, k={factor:.3f}"))
            modes.add((flip, bright))
            if len(modes) == 3:
                break
        sheet("train_augmentations", "Аугментация при загрузке обучающего кадра", panels, columns=4)
        sheets.append("train_augmentations")
    leaks = [d for d in duplicates if d["version"] == "final" and d["method"] in {"sha256", "pixels_sha256", "visual"}
             and d["cross_split"]]
    if leaks:
        row = leaks[0]
        frames = [final_by_path[row[f"image_{side}"]] for side in ("a", "b")]
        sheet("cross_split_similarity", "Пара похожих кадров из разных выборок",
              [(annotated_frame(f), f"{NAMES[f.split]} · {f.meta['image_id'][:12]}") for f in frames],
              columns=2)
        sheets.append("cross_split_similarity")
    return dict(sources=selected, sheets=sheets)
