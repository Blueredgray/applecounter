# AppleCounter

Код для статьи в журнал ВАК: считаем яблоки на деревьях по видео. Пайплайн
берёт ролик прохода камеры вдоль ряда, детектирует плоды (классический HSV
как нижняя граница и две версии YOLO), сопровождает их трекерами и выдаёт
число уникальных яблок с привязкой к участкам ряда. Задача — чтобы одно
физическое яблоко не попало в ответ дважды, поэтому основной предмет
сравнения здесь не сами детекции, а качество удержания идентификаторов.

Проект в активной разработке: результаты ниже — реальные прогоны, а не
демо-заглушки. Полный промежуточный отчёт с таблицами, метриками и
расшифровкой протокола: [report/REPORT.pdf](report/REPORT.pdf).

Дополнительные эксперименты по подсчёту и восстановлению траекторий собраны в
[сводке T1 и T2](report/experiments/README.md). Для запуска см.
[протокол](docs/experiment_protocol.md) и [описание модулей](docs/architecture.md).

## Что уже посчитано

Детекция на валидации MinneApple (331 изображения, в среднем 37 яблок на
кадр). Ниже — один и тот же кадр с разметкой детектора; жёлтым предсказания,
зелёным GT:

| HSV-бейзлайн | YOLOv8n (50 эпох) |
|---|---|
| ![hsv](report/figures/minneapple_hsv.png) | ![yolo8n](report/figures/minneapple_yolo8n.png) |

Цифры к картинкам (AP@0.50, свой протокол оценки, см. отчёт):

| Детектор | AP50 | Precision | Recall | F1 |
|---|---|---|---|---|
| HSV | 0.016 | 0.130 | 0.120 | 0.125 |
| YOLOv8n@640 | 0.656 | 0.759 | 0.698 | 0.727 |
| YOLO26s@1280 | 0.775 | 0.740 | 0.817 | 0.777 |

Трекинг оцениваем на T1 — датасете Villacres et al. (Zenodo 7384297,
Computers and Electronics in Agriculture, 2022): 1290 кадров одного прохода
с MOT-разметкой, 939 размеченных яблок. В дополнительной серии также использована T2 с 849 размеченными ID. Три соседних кадра с ID-метками треков (yolo8n +
BoT-SORT, кадры с максимальной плотностью сцены):

![t1_tracks](report/figures/t1_yolo8n_botsort.png)

| Детектор | Трекер | MOTA | IDF1 | ID switches |
|---|---|---|---|---|
| HSV | BoT-SORT | −0.121 | 0.045 | 15 |
| YOLOv8n | BoT-SORT | **0.278** | **0.468** | **81** |
| YOLOv8n | DeepSORT | 0.245 | 0.412 | 272 |
| YOLO26s | BoT-SORT | 0.262 | 0.431 | 72 |
| YOLO26s | DeepSORT | 0.215 | 0.345 | 249 |

В исходной матрице T1 у **YOLOv8n + BoT-SORT** самые высокие MOTA и IDF1.
При этом BoT-SORT насчитал 545 ID, DeepSORT с тем же детектором — 675 при 939
размеченных плодах. По одному итоговому числу нельзя установить, сколько
плодов пропущено и сколько учтено повторно. Для этого в новых запусках
с постоянными GT ID предусмотрен отчёт `count_audit`.

В [исходной матрице](report/results_all.csv) завершены 102 прогона.
На [T1](report/t1_results.csv) выполнено 6 комбинаций моделей и трекеров,
на [VideoFruitCounting](report/vfc_results.csv) — 96 прогонов на 16 видео.
Для VFC доступны метки границ участков. Пока нет независимого эталона числа
плодов, на этих записях оцениваем согласованность результатов.

## Запуск

Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,yolo,trackers,eval]"
.venv\Scripts\python.exe -m applecounter demo --out outputs\demo
.venv\Scripts\python.exe -m pytest
```

macOS / Linux — то же самое с `.venv/bin/pip` и `.venv/bin/python`. В Colab:
клонировать, `pip install -e ".[dev,yolo,trackers,eval]"`, дальше команды те
же. Для GPU ставьте PyTorch из `https://download.pytorch.org/whl/cu126`.

Один прогон по видео:

```powershell
.venv\Scripts\python.exe -m applecounter run --video flight.mp4 --out outputs\flight `
  --set detector.name=yolo `
  --set detector.yolo.weights=weights/runs/minneapple50/weights/best.pt `
  --set tracker.name=botsort
```

Исследовательская матрица (T1: 6 прогонов, VFC: 96; задачи со валидным
манифестом пропускаются, поэтому после сбоя прогон просто стартуешь заново):

```powershell
.venv\Scripts\python.exe scripts\run_matrix.py --dataset t1
.venv\Scripts\python.exe scripts\run_matrix.py --dataset vfc
```

## Данные

В репозиторий данные и веса не входят. MinneApple — публичный датасет
Henningson & Smith; T1 берётся с [Zenodo 7384297](https://zenodo.org/records/7384297);
VFC — [imatge-upc/VideoFruitCounting](https://github.com/imatge-upc/VideoFruitCounting).
Веса экспериментов обучены на MinneApple (YOLOv8n, 50 эпох, 640 px; YOLO26s,
40 эпох, 1280 px) и по запросу передаются соавторам; переобучить можно
командой `applecounter train`.

## ByteTrack и дополнительные эксперименты

В основном пайплайне `tracker.name=bytetrack` использует адаптер BoxMOT
в [track/external.py](src/applecounter/track/external.py).
[Дополнительные таблицы](report/experiments/README.md) получены с отдельной
реализацией ByteTrack из VideoFruitCounting. Для точного сравнения
фиксируйте реализацию, пороги и кэш детекций. Правила добавления трекера
описаны в [инструкции](docs/adding_a_tracker.md).

## Структура

`src/applecounter/` — пакет (детекция, трекинг, счёт, деревья, метрики,
CLI) · `scripts/` — матрица прогонов, ночной сценарий, сборка отчёта ·
`report/` — промежуточный отчёт и рисунки · `docs/` — протокол эксперимента,
план прогонов · `paper/` — черновик статьи (LaTeX) · `tests/` — тесты.

## Честные оговорки

- Старые результаты из первой версии кода сохранены локально в `outputs/`,
  но в выводы не идут: там не было корректных GT ID и границ деревьев.
- Метрики трекинга (MOTA/IDF1/IDSW) измеряют качество траекторий. Они —
  лучший доступный прокси «не пересчитать яблоко дважды», но не доказывают
  точность итогового счёта без count GT; для VFC такая разметка пока недоступна.
- Прогноз урожая в килограммах — только после полевой калибровки; до неё
  оценка иллюстративная.

Лицензия кода — MIT. Датасеты и внешние пакеты сохраняют свои лицензии.
