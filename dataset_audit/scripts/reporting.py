"""Machine-readable tables and narrative generated from the same measurements."""
import json
from collections import Counter

from inventory import NAMES, OUT, SPLITS, write_csv
from presentation import PLOT_TITLES

MIB = 2 ** 20


def ru(value):
    if value is None:
        return "н/д"
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    return f"{value:.2f}".replace(".", ",")


def label(counts):
    return ", ".join(f"{key} — {ru(value)}" for key, value in counts.items()) or "н/д"


def json_fields(row):
    return {k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, dict) else v
            for k, v in row.items()}


def emit_table(lines, headings, rows):
    lines += ["", "| " + " | ".join(headings) + " |", "| " + " | ".join(["---"]*len(headings)) + " |"]
    lines.extend("| " + " | ".join(str(cell).replace("|", " / ") for cell in row) + " |" for row in rows)
    lines.append("")


def dimensions(stats):
    width, height = stats["width_px"], stats["height_px"]
    if not width or not height:
        return "н/д"
    return " / ".join(f"{ru(width[key])} × {ru(height[key])}" for key in ("min", "max", "mean", "median"))


def save_reports(report, issues, duplicates):
    issue_counts = {}
    for entry in issues:
        issue_counts.setdefault(entry["version"], Counter())[f'{entry["status"]}/{entry["code"]}'] += 1
    duplicate_counts, cross_counts = {}, {}
    for row in duplicates:
        key = row["version"]
        duplicate_counts.setdefault(key, Counter())[row["method"]] += 1
        if row["cross_split"]:
            cross_counts.setdefault(key, Counter())[row["method"]] += 1
    report.update(issue_counts=issue_counts, duplicate_counts=duplicate_counts,
                  cross_split_duplicate_counts=cross_counts)
    final = report["versions"]["final"]
    fields = list(final)
    rows = []
    for name, row in report["sources"].items():
        rows.append(json_fields(dict(dataset=name, status=row["status"], path=row["path"],
                                     inventory_images=row["inventory_images"],
                                     inventory_label_files=row["inventory_label_files"],
                                     inventory_candidates=row["inventory_candidates"],
                                     inventory_annotations=row["inventory_annotations"],
                                     **(row["measured"] or {}))))
    for name, stats in report["versions"].items():
        rows.append(json_fields(dict(dataset=name, status="measured", **stats)))
    write_csv("datasets.csv", ["dataset", "status", "path", "inventory_images", "inventory_label_files",
                              "inventory_candidates", "inventory_annotations"] + fields, rows)
    write_csv("splits.csv", ["split"] + fields,
              [json_fields(dict(split=name, **row)) for name, row in report["splits"].items()])
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
                                     + "\n", encoding="utf-8")
    (OUT / "report.md").write_text(make_report(report), encoding="utf-8")
    lines = ["АУДИТ НАБОРА ДАННЫХ", "=" * 62, f'Каталог {report["root"]}', "",
             f'Всего  {ru(final["images"])} изображений, {ru(final["label_files"])} файлов разметки, '
             f'{ru(final["objects"])} рамок.', f'Положительных {ru(final["positive_images"])}; '
             f'с пустой разметкой {ru(final["negative_images"])}; без файла {ru(final["images_missing_labels"])}; '
             f'с некорректной разметкой {ru(final["images_invalid_labels"])}.',
             f'Повреждённых {ru(final["unreadable_images"])}; пары SHA-256 '
             f'{ru(duplicate_counts.get("final", {}).get("sha256", 0))}; визуальные кандидаты '
             f'{ru(duplicate_counts.get("final", {}).get("visual", 0))}.', ""]
    lines += [f'{NAMES[s]:<12} {row["images"]:>5} кадр.  {row["objects"]:>5} рамок  '
              f'{row["collisions"]:>3} коллизий'
              for s, row in report["splits"].items()]
    lines += ["", f'Сетка {report["grid"]} × {report["grid"]} при шаге {report["stride"]}. '
              f'{final["collisions"]} коллизий в {final["collision_images"]} кадрах.',
              f'Между выборками  {label(cross_counts.get("final", {}))}.', "",
              "Отсутствующие исходники"]
    missing = [NAMES[key] for key, row in report["sources"].items() if row["status"] == "missing_raw"]
    lines += [("  " + ", ".join(missing)) if missing else "  Все исходники доступны.", "",
              "Файлы отчёта  dataset_audit/"]
    (OUT / "terminal_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")


def make_report(report):
    f = report["versions"]["final"]
    facts = report["comparison"]
    lines = ["# Формирование и подготовка набора данных", "",
             f'Текущий набор в `{report["root"]}/` состоит из **{ru(f["images"])} изображений** и '
             f'**{ru(f["objects"])} рамок**. Одна версия разметки хранится в YOLO TXT, вторая — в '
             "таблицах CSV для собственного детектора. Размеры и форматы измерены после декодирования "
             "файлов. Объекты и геометрия в основных таблицах относятся к YOLO TXT.", "",
             "## Исходные источники", ""]
    missing = [NAMES[k] for k, row in report["sources"].items() if row["status"] == "missing_raw"]
    if missing:
        lines += ["В проверенных путях отсутствуют следующие исходники.", "",
                  *[f"- {name}" for name in missing], "",
                  "Для них приведены сведения исторической инвентаризации сборщика. По этим данным "
                  "нельзя пересчитать объём, разрешения, каналы, целостность, классы или геометрию рамок "
                  "для полных источников. Исторический учёт ограничен каталогами из конфигурации "
                  "сборщика. Столбец «Кандидаты» относится к индексации сборщика перед квотированием.",
                  "",
                  "[Сохранённая инвентаризация](../dataset_builder/output/yolo_1000_full_custom/inventory.json)."]
    emit_table(lines, ["Источник", "Статус", "Изображения", "Файлы меток", "Размеченные объекты",
                       "Кандидаты", "В сборке", "В итоге"],
               [[NAMES[key], "на диске" if row["measured"] is not None else "журнал",
                 ru(row["measured"]["images"] if row["measured"] is not None else row["inventory_images"]),
                 ru(row["measured"]["label_files"] if row["measured"] is not None else row["inventory_label_files"]),
                 ru(row["measured"]["objects"] if row["measured"] is not None else row["inventory_annotations"]),
                 ru(row["inventory_candidates"]), ru(report["base_sources"][key]["images"]),
                 ru(report["final_sources"][key]["images"])]
                for key, row in report["sources"].items()])
    lines += ["Для RoboCup MSL журнал перечисляет контейнеры SQLite и записи в них. В части каталогов "
              "сборщик использовал отдельные TXT, общее число таких файлов журнал не фиксирует. "
              "Для OIST число объектов из журнала включает шайбы и оба класса роботов. RobotDetection "
              "добавлен в таблицу, поскольку он присутствует в сборке и итоговом экспорте.", "",
              "## Сопоставление версий и выборок"]
    emit_table(lines, ["Версия", "Кадры", "Файлы меток", "Рамки", "Без объектов", "Изображения и метки, МиБ",
                       "Весь каталог, МиБ", "Формат", "Каналы", "Разрешение, пикс."],
               [[NAMES[k], ru(row["images"]), ru(row["label_files"]), ru(row["objects"]),
                 ru(row["negative_images"]), ru(row["data_bytes"]/MIB), ru(row["tree_bytes"]/MIB),
                 label(row["formats"]), label(row["channels"]), label(row["resolutions"])]
                for k, row in report["versions"].items()])
    emit_table(lines, ["Выборка", "Кадры", "Доля, %", "TXT", "Рамки YOLO", "Рамки CSV", "Пустые метки",
                       "Без метки", "Некорректная метка", "Изображения и метки, МиБ", "Коллизии CSV"],
               [[NAMES[s], ru(row["images"]), ru(row["images"]*100/max(1,f["images"])), ru(row["label_files"]),
                 ru(row["objects"]), ru(report["csv_objects"].get(s, 0)), ru(row["negative_images"]),
                 ru(row["images_missing_labels"]), ru(row["images_invalid_labels"]),
                 ru(row["data_bytes"]/MIB), ru(row["collisions"])] for s, row in report["splits"].items()])
    lines += [f'Классы итогового набора — {label(f["classes"])}. Минимум, максимум, среднее и медиана '
              f'ширины и высоты по декодированным файлам, в пикселях — {dimensions(f)}.',
              "Байты в отчёте означают логический размер файлов. Весь каталог включает служебные "
              "файлы и лежащий в нём ZIP. Папки выборок учитываются по изображениям и TXT.", ""]
    geometry = f["box_geometry"]
    if geometry:
        emit_table(lines, ["Свойство рамки", "Минимум", "Максимум", "Среднее", "Медиана", "P05", "P95"],
                   [[title, *[ru(geometry[key][value]*factor) for value in
                              ("min", "max", "mean", "median", "p05", "p95")]]
                    for key, title, factor in (
                        ("width_px", "Ширина, пикс.", 1), ("height_px", "Высота, пикс.", 1),
                        ("width_relative", "Ширина, % от кадра", 100),
                        ("height_relative", "Высота, % от кадра", 100),
                        ("area_relative", "Площадь, % от кадра", 100),
                        ("aspect_w_h", "Отношение ширины к высоте", 1),
                    )])
    lines += [f'Распределение числа рамок на кадр («рамок на кадр — число кадров») — '
              f'{label(dict(sorted(f["objects_per_image"].items())))}.', "",
              "[Статистика по наборам](datasets.csv) · [Статистика по выборкам](splits.csv) · "
              "[Полная сводка](summary.json).", "", "## Целостность разметки и контроль утечки", ""]
    counts = report["issue_counts"].get("final", {})
    lines += [f'Декодировано {ru(f["readable_images"])} файлов. Нечитаемых изображений — '
              f'{ru(f["unreadable_images"])}. Изображений без соответствующего TXT — '
              f'{ru(f["images_missing_labels"])}. TXT без изображения — '
              f'{ru(counts.get("confirmed/orphan_label", 0))}. '
              "Пустой TXT считается пустой разметкой. Отсутствующий TXT, ошибка формата и "
              "неподтверждённое отсутствие видимого робота отмечаются отдельно.", ""]
    emit_table(lines, ["Проверка итогового набора", "Случаи"],
               [[title, ru(counts.get(f"{status}/{code}", 0))]
                for title, code, status in (
                    ("Некорректный формат YOLO", "yolo_invalid_format", "confirmed"),
                    ("Некорректный класс YOLO", "yolo_invalid_class", "confirmed"),
                    ("Не положительная площадь YOLO", "yolo_nonpositive_area", "confirmed"),
                    ("Ошибка границ YOLO", "yolo_out_of_bounds", "confirmed"),
                    ("Погрешность у границы YOLO до 1e-5", "yolo_bounds_rounding", "review"),
                    ("Повтор строки YOLO", "yolo_duplicate_row", "confirmed"),
                    ("Некорректный формат CSV", "csv_invalid_format", "confirmed"),
                    ("Некорректный класс CSV", "csv_invalid_class", "confirmed"),
                    ("Не положительная площадь CSV", "csv_nonpositive_area", "confirmed"),
                    ("Выход за границы CSV", "csv_out_of_bounds", "confirmed"),
                    ("Повтор строки CSV", "csv_duplicate_row", "confirmed"),
                    ("Несоответствие YOLO и CSV", "yolo_csv_mismatch", "confirmed"),
                )])
    lines += [f'При размере {report["image_size"]} × {report["image_size"]} и шаге {report["stride"]} '
              f'проверено {ru(f["collision_checked"])} кадров через `encode_targets` на координатах '
              f'CSV в float32. Сетка {report["grid"]} × {report["grid"]}. '
              f'Найдено **{ru(f["collisions"])} коллизий в {ru(f["collision_images"])} кадрах**. '
              "При совпадении ячейки остаётся рамка большей площади. В числах выше каждую отброшенную "
              "рамку учитывали как одну коллизию. Проверка при отражении каждого кадра дала "
              f'{ru(f["flipped_collisions"])} коллизий в {ru(f["flipped_collision_images"])} кадрах. '
              "Коллизия характеризует представление двух объектов на сетке. Корректность исходной "
              "разметки проверяется отдельно.", ""]
    emit_table(lines, ["Тип совпадения", "Пары в итоговом наборе", "Между выборками"],
               [[title, ru(report["duplicate_counts"].get("final", {}).get(key, 0)),
                 ru(report["cross_split_duplicate_counts"].get("final", {}).get(key, 0))]
                for key, title in (
                    ("sha256", "Полное совпадение файлов SHA-256"),
                    ("pixels_sha256", "Совпадение декодированных RGB-пикселей при разных файлах"),
                    ("visual", "Потенциальное визуальное совпадение"),
                    ("same_original_id", "Общий идентификатор исходного кадра"),
                    ("capture_group", "Общая съёмочная группа, по представителю от каждой выборки"),
                )])
    groups = report["provenance"]
    cross_groups = len(groups["capture_group"]["cross_split_groups"])
    lines += ["Визуальные кандидаты отобраны по pHash (расстояние Хэмминга ≤ 5) и среднему абсолютному "
              "различию RGB на миниатюре 48 × 48 (≤ 4 из 255). Метод ориентирован на близкие по "
              "композиции кадры и может пропустить сильные повороты или обрезки. Одинаковый "
              "`original_image_id` фиксирует происхождение варианта. Съёмочная группа может "
              "содержать разные кадры одной сцены.", "",
              f'Между выборками обнаружено **{ru(cross_groups)} пересекающихся съёмочных групп**. '
              f'Идентификаторы одних и тех же исходных кадров пересекли выборки в '
              f'{ru(len(groups["same_original_id"]["cross_split_groups"]))} случаях. '
              "Пересечения групп и визуальные пары важны при интерпретации независимости оценок.", "",
              "[Нарушения и диагностические события](issues.csv) · [Очередь просмотра](manual_review.csv) · "
              "[Совпадения и пересечения](duplicates.csv).", "", "## Что изменилось между версиями", ""]
    saved = report["archive_320"]
    if saved and saved["status"] == "measured":
        lines += [f'Сборка 320 × 320 сохранена внутри RAR. Её таблица `images.csv` '
                  f'{"побайтово совпадает с таблицей" if saved["images_csv_identical"] else "отличается от таблицы"} '
                  f'сборки 640 × 640. По журналу аугментаций с кадрами архива связаны '
                  f'{ru(saved["augmentation_logged"])} преобразованных кадров. '
                  "Сопоставление изображений 320 и 640 даёт примеры поворота с отражением и без него. "
                  f'[Архив сборки](../{saved["path"]}).', ""]
    emit_table(lines, ["Источник", "Кандидаты", "Проверено при отборе", "Принято",
                       "Отклонено при попытке", "Отбор до них не дошёл"],
               [[NAMES[key], ru(row["indexed"]), ru(row["attempted"]), ru(row["selected"]),
                 ru(row["attempted_rejected"]), ru(row["unattempted"])]
                for key, row in report["sampling"].items()])
    lines += ["В сборке 640 × 640 квоты заполнялись по частям источника и категориям фона. "
              "Колонка «Отбор до них не дошёл» вычислена как число индексированных кандидатов минус "
              "число попыток отбора. Качество этих файлов неизвестно. В журнале до отбора отдельно "
              "отмечены изображения RoboCup MSL без метки робота и без файла или записи разметки. "
              "При отборе зафиксированы дефекты файлов или геометрии, повторные варианты одного "
              "кадра, точное совпадение и несколько решений по визуальному сходству. Диагностические "
              "строки `similar_kept` сопровождают сохранение кадра.", ""]
    counts_hist = Counter()
    for data in report["sampling"].values():
        counts_hist.update(data["journal_codes"])
    if counts_hist:
        lines += ["Коды исторической проверки — " + label(counts_hist) + ".", ""]
    links = groups["same_original_id"]
    lines += [f'В итоговом наборе имеется {ru(links["groups"])} пар «источник / исходный кадр». '
              f'Кратность сохранённых вариантов — {label(links["multiplicity"])}. '
              f'По `image_id → original_image_id`, источнику и группе для '
              f'{ru(sum(facts["absent_sources"].values()))} кадров сборки варианты в итоговом наборе '
              f'не найдены ({label(facts["absent_sources"])}). Причины отсутствия в экспорте '
              "в доступных журналах не записаны.", ""]
    moved = sum(v for k, v in facts["split_transitions"].items() if k.split(" → ")[0] != k.split(" → ")[1])
    lines += [f'По трассировке исходного идентификатора {ru(moved)} кадров перешли в другую выборку. '
              "Матрица переходов в `summary.json` учитывает каждый исходный кадр один раз. "
              "Связь по метаданным подтверждает состав и миграцию выборок. Полная история "
              "исправлений между сборкой и Roboflow потребовала бы промежуточного проекта разметки.", ""]
    if facts["revision_manifest_checks"]:
        lines += [f'Сопоставление двух сохранённых версий выявило {ru(facts["changed_label_files"])} '
                  f'изменённых YOLO-файла и {ru(facts["changed_image_files"])} изменённых изображений. '
                  f'SHA-256 таблиц {"совпали с манифестом редакции" if all(facts["revision_manifest_checks"].values()) else "содержат расхождения с манифестом редакции"}. '
                  "Для изменённых кадров приведены "
                  "парные изображения с фактической разметкой. Историческая модельная очередь "
                  "отобрана по предсказаниям D_exp11/D_exp14 и не даёт подтверждения семантического дефекта.", ""]
    if counts.get("confirmed/yolo_duplicate_row") and counts.get("confirmed/yolo_csv_mismatch"):
        lines += [f'В текущем экспорте повторных строк в YOLO TXT — '
                  f'{ru(counts["confirmed/yolo_duplicate_row"])}, расхождений с CSV — '
                  f'{ru(counts["confirmed/yolo_csv_mismatch"])}. На иллюстрации для проверки '
                  "повторяющиеся рамки выделены красным.", ""]
    if f["negative_images"]:
        negative_sources = {NAMES.get(k, k): values["negative_images"]
                            for k, values in report["final_sources"].items() if values["negative_images"]}
        lines += ["Источники кадров с пустыми метками в текущем экспорте — "
                  + label(negative_sources) + ". Эти файлы размечены как кадры без объектов. "
                  "По пустому TXT нельзя установить, вызвано ли отсутствие рамок операторской "
                  "разметкой, обрезкой или другим преобразованием.", ""]
    archive = report["archive"]
    if archive:
        lines += [f'В ZIP Roboflow и каталоге итогового набора побайтово совпадают '
                  f'{ru(archive["matching_files"])} файлов изображений и меток. '
                  f'Различающихся пар — {ru(archive["different_files"])}. Только на диске — '
                  f'{ru(archive["local_only"])}, только в ZIP — {ru(archive["archive_only"])}.', ""]
    lines += ["[Подтверждённые изменения](changes.csv) · [Программы обработки](preprocessing.md).", "",
              "## Графики и примеры", ""]
    lines.extend(f'{i}. [{title}](plots/{i:02}.png) · [SVG](plots/{i:02}.svg)'
                 for i, title in enumerate(PLOT_TITLES, 1))
    lines += ["", "Иллюстрации для источников без исходных файлов взяты из сохранённой сборки. "
              "Рамки поверх изображений нарисованы из соответствующего TXT. Цветные ячейки в "
              "примерах коллизий построены по CSV.", ""]
    for key, examples in report["examples"]["sources"].items():
        lines.append(f'- [{NAMES[key]}](examples/source_{key}.png) · {examples["origin"].lower()}.')
    captions = {
        "encoder_collisions": "Коллизии в выходной сетке",
        "current_annotation_issues": "Ошибки или расхождения в текущей разметке",
        "roboflow_export": "Сохранённые варианты Roboflow",
        "historical_augmentation": "Архивные примеры поворота с отражением и без него",
        "preprocessing": "Вход и результат предварительной обработки",
        "train_augmentations": "Отражение и яркость при загрузке",
        "cross_split_similarity": "Кандидат в визуальные дубликаты из разных выборок",
    }
    for key in report["examples"]["sheets"]:
        title = captions.get(key, f'Редакция разметки кадра {key.removeprefix("revision_")}')
        lines.append(f"- [{title}](examples/{key}.png).")
    lines += ["", "## Повторный запуск", "",
              "Из корня проекта в окружении с Python 3.10+ и пакетами "
              "`numpy`, `Pillow`, `matplotlib`, `PyYAML` и `torch` выполните", "",
              '```powershell',
              '& "D:/Programs/Miniconda/envs/CNN2d_detector/python.exe" -B dataset_audit/scripts/audit.py',
              '```', "",
              "На другой машине можно вызвать `python -B dataset_audit/scripts/audit.py`. "
              "Аргумент `--raw-root` указывает корень структуры из `dataset_builder/config.json`; "
              "`--oist-root` указывает отдельный каталог OIST с `images/` и `labels.json`. "
              "`--dataset` задаёт каталог итогового набора. `--image-size` и `--stride` "
              "выбирают геометрию проверки целевого тензора. Для дополнительного анализа RAR "
              "нужен UnRAR в PATH или в стандартной папке WinRAR.", ""]
    return "\n".join(lines)
