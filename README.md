# Детектор мобильных роботов

Курсовой проект по нейронным сетям и искусственному интеллекту. Данное README является подробной инструкцией для запуска и проверки работоспособности кода.
Собственная свёрточная сеть детектирует объекты одного класса (мобильный робот) на RGB-изображениях. Ранний вариант C и итоговый вариант D реализованы в PyTorch. Модель D_exp43 получает пакет тензоров `[B, 3, 512, 512]`, возвращает `[B, 5, 64, 64]` и содержит 2 198 437 обучаемых параметров. Пять выходных каналов кодируют уверенность, два смещения центра и два логарифмических размера.

## 1. Состав и перенос проекта

Распакуйте архив в **новый** каталог. Все команды ниже выполняются в его корне (Windows PowerShell; однострочные команды Python также подходят для Linux при переносимых путях).

```text
course_project/
  README.md
  requirements.txt
  requirements-yolo.txt
  config.py                   # общие параметры, в т.ч. старые значения для совместимости
  train.py                    # обучение одной конфигурации
  evaluate.py                 # оценка весов на val или test
  compare_predictions.py      # визуализация и кэш выходов на val
  diagnose_localization.py    # анализ локализации по кэшу
  test.py                     # офлайн-отчёт по выполненным экспериментам
  optuna_optimizer.py         # поиск гиперпараметров и порогов на val
  benchmark_efficiency.py     # время и память: объём train, применение
  final_comparison.py         # сравнение D и YOLO26n на общих val/test
  src/                        # модель, данные, функция потерь, декодирование, метрики
  tools/
    check_dataset.py          # проверка готового CSV-датасета без изменений данных
    benchmark_strides.py      # раннее сравнение шагов 8 и 4 на синтетических данных
  configs/                    # извлечённые параметры D_exp40, D_exp41, D_exp43
  reference_results/          # сохранённые сводки исходных опытов (не новые вычисления)
  dataset/                    # набор подготовленных данных
  results/                    # история результатов тестовых обучений
  runs/                       # веса и параметры обучения YOLO26n
  docs/                       # готовый отчёт
```

## 2. Окружение

Характеристики ПК, на котором обучалась сеть: Windows 11, Python 3.12.14, PyTorch 2.15.0+cu132 (CUDA 13.2), Ultralytics 8.4.250; для Optuna зафиксирована версия 5.1.0. ПК: Intel Core i5-13400F, NVIDIA GeForce RTX 2060 SUPER, 16 ГБ DDR5. Для оценки на ноутбуке допускается CPU. Это измеренная конфигурация, не минимальные аппаратные требования.

Если на компьютере уже есть рабочее окружение (например, Conda), активируйте его. Не переустанавливайте исправно работающую CUDA-сборку PyTorch. Для нового окружения:

```powershell
conda create -n robot-detector python=3.12 -y
conda activate robot-detector
```

Сначала установите совместимую сборку PyTorch (и torchvision для YOLO), выбрав CPU или NVIDIA CUDA по инструкции установки на https://pytorch.org/get-started/locally/. Затем:

```powershell
python -m pip install -r requirements.txt
python -c "import torch, pandas, numpy, PIL, optuna, matplotlib, psutil; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Для сравнения с YOLO26n дополнительно:

```powershell
python -m pip install -r requirements-yolo.txt
python -c "import ultralytics; print(ultralytics.__version__)"
```

При недоступности зафиксированных версий используйте существующее проверенное окружение или совместимые версии, указав отличия в протоколе. Не считайте совпадение seed гарантией побитового воспроизведения на другом GPU/версии библиотеки. После установки сохраните фактические версии:

```powershell
python -m pip freeze > environment.txt
```

## 3. Готовый набор данных

Программа использует CSV-разметку в пикселях. В `images.csv` обязательны `image_id`, `path`, `split`, `source`; в `annotations.csv` — `image_id`, `xmin`, `ymin`, `xmax`, `ymax` (при наличии `class_id` он должен быть 0). Сохраните все дополнительные поля происхождения, группы и идентификаторы съёмки. Не изменяйте порядок и содержание CSV для повторения исходного опыта. Изображения должны уже иметь размер 512×512; загрузчик не выполняет масштабирование. Отсутствие строк с данным ID в annotations.csv означает фон.

| Разбиение | Файлов | Рамок по CSV |
|---|---:|---:|
| train | 1818 | 4464 |
| val | 173 | 434 |
| test | 86 | 246 |
| Всего | 2077 | 5144 |

YOLO содержит 5147 строк разметки (3 повторяющиеся записи в train отсутствуют в CSV). Это зафиксированная особенность исходного эксперимента; не изменяйте метки для повторения его чисел. В train есть офлайн-аугментированные файлы и дополнительно применяются случайные отражения и изменение яркости при загрузке. Val/test при загрузке не аугментируются.

```powershell
python -m tools.check_dataset --root dataset --reference
```

Проверка читает все изображения, проверяет размеры, CSV, координаты, уникальность ID/путей, распределение и известные SHA-256 исходных CSV. Ошибки приводят к ненулевому коду возврата. Предупреждения о группах не являются автоматическим исправлением разбиения: исходные кадры разделены, однако отдельные группы роботов/съёмок присутствуют в нескольких частях согласно аудиту. Для другого набора исключите `--reference` и укажите фактический размер через `--image-size`. Проверка не заменяет исторический аудит сходства, ручную проверку и условия лицензирования.

## 4. Обучение D_exp43

Параметры восстановлены из сохранённого отчёта D_exp43 (см. `configs/D_exp43.json`; это извлечение из report.json, а не оригинальный файл settings.json). Запуск ниже использует идентификатор **143**, чтобы не перезаписывать эксперимент 43. Папка `results/D_exp143` не должна существовать. Если нужна именно исходная нумерация на чистом проекте без исходных весов, выберите `--experiment 43`.

```powershell
python train.py --experiment 143 --root dataset --mode D --image-size 512 --output-stride 8 --device cuda --no-amp --epochs 100 --patience 100 --batch-size 4 --workers 0 --threads 6 --seed 42 --optimizer adamw --lr 0.001 --weight-decay 0.0001 --adam-betas 0.9 0.999 --adam-eps 1e-8 --stem-channels 16 --stage-channels 24 48 64 96 --stage-blocks 2 4 8 7 --stage-dilations 1 1 1 1 --fusion-channels 64 --head-channels 64 --activation relu --decoupled-head --upsample-mode nearest --offset-weight 2 --size-weight 2 --negative-weight 4 --smooth-l1-beta 1 --hard-negative-fraction 0.1 --hard-negative-mix 0.8 --quality-target-mix 1 --focal-gamma 0 --gaussian-sigma 0 --score-threshold 0.5 --nms-threshold 0.45 --top-k 100 --quality
```

Для CPU замените `--device cuda` на `--device cpu` (и при необходимости `--threads 6` на `--threads 4`). Не включайте AMP на CPU. Для короткой проверки запуска используйте отдельный ID и `--epochs 1 --patience 1`. Для C_exp04 на соответствующем **историческом** наборе 320×320 (путь условный):

```powershell
python train.py --experiment 104 --root dataset320 --mode C --image-size 320 --output-stride 8 --dilation 3 --device cpu --no-amp --epochs 100 --patience 100 --batch-size 4 --threads 6 --workers 0 --seed 42 --lr 0.001 --weight-decay 0.0001 --negative-weight 1 --score-threshold 0.5 --nms-threshold 0.45 --top-k 100
```

Параметры ранней C в старом журнале не полностью фиксировались; приведённая команда воспроизводит известную конфигурацию, но не гарантирует тождество исторической реализации обучения. В текущем коде оставлены ветви A/B для совместимости старых весов, хотя основное исследование посвящено только C/D.

Результаты обучения: `settings.json` (фактическая конфигурация), `history.csv` (ошибка, метрики, время, память CUDA), `best_model.pth` (максимум AP50 на val, при равенстве минимальная ошибка), `last_model.pth` (последняя эпоха). Q — интегральная оценка качества на val при пороге 0,5; опция `--quality` требует объектов, собственного источника с именем `custom` и фоновых изображений на val. Рабочий порог 0,7 используется после обучения; не переносите его в запуск с `--quality`. Аргументы по умолчанию в config.py также поддерживают старые опыты, поэтому для итогового запуска используйте указанную команду явно.

## 5. Оценивание, визуализация и отчёт

Для исходного D_exp43 нужны его оригинальные веса. Для новой модели замените 43 на 143 в путях и используйте её собственные settings. Перед окончательной оценкой зафиксируйте пороги на val. Только после этого выполните тест.

```powershell
python evaluate.py --root dataset --checkpoint results/D_exp43/best_model.pth --split val --device cpu --score-threshold 0.7 --nms-threshold 0.45 --top-k 100
python evaluate.py --root dataset --checkpoint results/D_exp43/best_model.pth --split test --device cpu --score-threshold 0.7 --nms-threshold 0.45 --top-k 100
```

`evaluate.py` печатает JSON: ошибки, AP50, Precision, Recall, F1, TP/FP/FN, время, при CUDA также память. Добавленные опции порогов не меняют весов; если их не указать, используются значения из сохранённой контрольной точки. AP50 при этой оценке определяется внутренней метрикой сети; итоговое сравнение с YOLO использует свой единый протокол с нижним порогом 0,001, поэтому небольшие различия AP допустимы.

Полная визуализация **валидации** и диагностика по выходам сети при рабочей точке:

```powershell
python compare_predictions.py --root dataset --experiment 43 --modes D --device cuda --score_threshold 0.7 --nms-threshold 0.45 --top-k 100 --cache-logits --output results/visualization_exp43_repeat
python diagnose_localization.py --root dataset --cache results/visualization_exp43_repeat/raw_logits.pth --modes D --output results/localization_exp43_repeat
python test.py --experiment 43 --modes D --visualization results/visualization_exp43_repeat --localization results/localization_exp43_repeat --output results/report_exp43_repeat
```

На CPU замените `--device cuda` на `--device cpu`. Выходы: изображения с ограничивающими рамками, `predictions.csv`, `statistics.csv`, кэш необработанного выходного тензора, диагностические таблицы, сводный отчёт и графики. `test.py` не обучает сеть и не оценивает test — он обрабатывает историю и сохранённые результаты val. Для Q при исторических порогах получите отдельную визуализацию/диагностику с `--score_threshold 0.5` (и новыми каталогами). При 0,7 test.py не рассчитывает итоговую Q: её следует рассчитывать только при подтверждённом пороге 0,5. Для графиков ошибок нужен оригинальный `results/D_exp43/history.csv`, а не CSV от другого запуска.

## 6. Автоматический подбор гиперпараметров (Optuna)

Исследования обучения используют Q лучшей по AP50 эпохи. Поиск постобработки использует F1 при ограничении Recall ≥ 0,65. В обоих случаях критерии рассчитываются только на val. `configs/` содержит извлечённые исторические параметры; в случае наличия оригинальных `results/D_expXX/settings.json` следует использовать их. При изменении настроек, устройства или исходников задавайте новое имя исследования.

Примеры воспроизведения этапов:

```powershell
python optuna_optimizer.py --study objectness --name repeat_objectness --baseline-settings configs/D_exp40.json --root dataset --device cuda --trials 20 --epochs 100
python optuna_optimizer.py --study localization --name repeat_localization --baseline-settings configs/D_exp41.json --root dataset --device cuda --trials 20 --epochs 60
python optuna_optimizer.py --study optimizer --name repeat_optimizer --baseline-settings configs/D_exp43.json --root dataset --device cuda --trials 20 --epochs 100
python optuna_optimizer.py --study combined --name repeat_combined --baseline-settings configs/D_exp43.json --root dataset --device cuda --trials 20 --epochs 100
```

20 — пример бюджета для запуска, а не утверждение о точном числе исторических trial; для точного повторения используйте журнал конкретной серии. Перед поиском постобработки выполните полную визуализацию val с `--cache-logits`, как в разделе 5. Затем:

```powershell
python optuna_optimizer.py --study postprocessing --name repeat_postprocessing43 --baseline-settings configs/D_exp43.json --root dataset --cache results/visualization_exp43_repeat/raw_logits.pth --trials 150 --min-recall 0.65
```

Для вновь обученной модели укажите фактический settings.json соответствующего опыта и его кэш. Результаты находятся в `results/optuna/<name>/`: `trials.csv`, `best_params.json`, `study_settings.json`, БД исследования и графики. Ограничения пространства поиска заданы в исходнике. Настройка порогов по test не допускается.

## 7. Измерение ресурсов

Для исследования масштаба обучения используются вложенные подвыборки train 25/50/100 %, фиксированный seed и одна и та же val. Запуски начинаются заново, не меняют исходные веса.

```powershell
python benchmark_efficiency.py --mode scale --root dataset --settings configs/D_exp43.json --device cuda --epochs 3 --threads 6 --seed 42 --fractions 25 50 100 --output results/benchmark_scale_repeat
python benchmark_efficiency.py --mode inference --root dataset --checkpoint results/D_exp43/best_model.pth --device cuda --threads 6 --images 30 --warmup 5 --output results/benchmark_inference_gpu_repeat
python benchmark_efficiency.py --mode inference --root dataset --checkpoint results/D_exp43/best_model.pth --device cpu --threads 6 --images 30 --warmup 5 --output results/benchmark_inference_cpu_repeat
```

Для точной контрольной суммы конфигурации scale используйте оригинальный settings.json, так как configs получены из отчёта. Выходы: время обучения/валидации, пиковая RAM/VRAM, время подготовки, пропускная способность, задержка отдельных изображений. Для исторического исследования шага сетки (синтетика, 640×640):

```powershell
python -m tools.benchmark_strides --device cpu --batch-size 1 --threads 4 --warmup 2 --steps 10 --output benchmark_stride_cpu.json
```

## 8. Сравнение с YOLO26n

Исходный эталонный запуск YOLO26n выполнен с нуля на исходной YOLO-разметке, размер 512, 100 эпох, seed 42. Для переоценки обучение не требуется, достаточно оригинального `best.pt` и контрольной точки D. Если нужно повторить обучение YOLO, сохраните исходный `args.yaml` и `dataset/yolo_compare.yaml`, исправьте в копиях только пути после переноса. При обучении с нуля задавайте архитектуру `yolo26n.yaml`, не предобученный `yolo26n.pt`. Пример запуска с сохранённой конфигурацией (проверьте параметры и пути YAML перед выполнением):

```powershell
yolo detect train cfg=runs/detect/results/yolo26n_scratch/args.yaml model=yolo26n.yaml data=dataset/yolo_compare.yaml pretrained=False resume=False exist_ok=False imgsz=512 epochs=100 seed=42 project=results name=yolo26n_repeat device=0
```

Файл args.yaml в переданном архиве отсутствует; без него точные настройки обучения YOLO не подтверждены. Для итогового сравнения сохранённых весов:

```powershell
python final_comparison.py --root dataset --d-checkpoint results/D_exp43/best_model.pth --yolo-checkpoint runs/detect/results/yolo26n_scratch/weights/best.pt --devices cuda cpu --eval-device cuda --threads 6 --seed 42 --benchmark-images 30 --warmup 5 --d-score 0.7 --d-nms 0.45 --d-top-k 100 --yolo-score 0.349 --yolo-nms 0.70 --yolo-max-det 300 --ap-min-score 0.001 --output results/final_comparison_repeat
```

Для ноутбука замените `--devices cuda cpu --eval-device cuda` на `--devices cpu --eval-device cpu` и выберите новый выходной каталог. Вычисляются качество на val/test и время с памятью на указанном оборудовании. Результаты: `quality_comparison.csv`, `latency_comparison.csv`, `protocol.json`, метрики, CSV объектов и примеры детекции.
  **Важно** - после обновления архитектуры время обучения на ноутбуке сильно выросло, так что может занимать довольно продолжительное время.

Зафиксированные результаты исходного сравнения находятся в `reference_results/final_comparison/` (AP50 и F1 на независимом test: D — 69,45 % и 69,16 %; YOLO26n — 79,22 % и 75,53 %). Они не являются результатом запуска очищенного комплекта.

Контрольные суммы исходных лучших весов записаны в `reference_results/final_comparison/D_cuda/environment.json` и `YOLO26n_cuda/environment.json`. Для проверки переноса используйте:

```powershell
Get-FileHash results/D_exp43/best_model.pth -Algorithm SHA256
Get-FileHash runs/detect/results/yolo26n_scratch/weights/best.pt -Algorithm SHA256
```