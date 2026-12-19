# Avito Bootcamp — Search Ads Ranking (`NDCG@10`)

Решение задачи ранжирования объявлений в поисковой выдаче Avito ([репозиторий](https://github.com/andreykl28/bootcamp)). Здесь находятся скрипты для расчёта признаков, обучения моделей, инференса, упаковки ответа и ноутбуки для запуска в Google Colab.

> **Где всё запускается:** локально без установки ML-библиотек запускаются pure-Python тесты метрики (`tests/test_metrics.py`). Расчёт эмбеддингов, обучение cross-encoder и ансамблей выполняются в Google Colab (Tesla T4) с данными на Google Drive. Зафиксированные результаты (5-fold LODO OOF / Stepik LB по 10 466 выдачам):
> - `pctr` baseline: `OOF = 0.274857` (Day 4: `0.263564`)
> - `LightGBM LambdaRank` (baseline, Day 4 holdout): `0.285615`
> - `v1` (`rubert-tiny2` + 4 модели): `OOF = 0.319156`, `Stepik LB = 0.30984282`
> - `v2` (`rubert-tiny2` + `multilingual-e5-small` + Top-20 Listwise Cross-Encoder + 5 моделей): `OOF = 0.320860`, **`Stepik LB = 0.31351916`**
> - `v1 + v2` blend (9 моделей): `OOF = 0.320909`, `Stepik LB = 0.31348342`

## Задача и метрика

- **Данные** (исключены из git через `.gitignore`):
  - `train.csv.gz` — 3 241 272 показов (95 040 поисков, дни `0..4`, из них 31 292 выдач с `target > 0`).
  - `test.csv.gz` — 979 632 показов (29 368 поисков, дни `8..12`).
  - `sample_submission.csv` и `pack_submission.py` — шаблон и скрипт упаковки топ-10 объявлений по каждому `search_id` в `submission-top10.txt`.
- **Таргет**: `target` ∈ `{0, 1, 3}` за 24 часа после показа (`0` — нет открытия и контакта, `1` — открытие карточки без контакта, `3` — контакт).
- **Метрика**: средний `NDCG@10` по выдачам, где есть хотя бы один `target > 0`. Вклад позиции `i` (с 1) равен `target / log2(i + 1)`; при равном `score` выше оказывается объявление с лексикографически меньшим `item_id`.

## Структура проекта

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_colab_baseline.ipynb        # Быстрый бейзлайн (LightGBM LambdaRank) в Colab
│   ├── 02_colab_full_pipeline.ipynb   # v1 пайплайн: rubert-tiny2 + 4-модельный ансамбль
│   └── 03_colab_v2.ipynb              # v2 пайплайн: E5 + Listwise Cross-Encoder + 5-модельный ансамбль
├── src/
│   ├── __init__.py
│   ├── metrics.py                     # Точный NDCG@10 (pure Python + grouped NumPy)
│   ├── ranking_utils.py               # Смежность групп, фильтрация, z-score, dtypes, упаковка ответа
│   ├── features.py                    # Табличные, внутрипоисковые и лексические / BM25-признаки
│   ├── transductive.py                # Target-free агрегаты по item_id, category, location_id
│   ├── embed_t4.py                    # Кэширование FP16-эмбеддингов (rubert-tiny2 / me5-small) на T4 GPU
│   ├── cross_encoder_t4.py            # 5-fold LODO Listwise Cross-Encoder на Top-20 кандидатах (T4 GPU)
│   ├── train_baseline.py              # Бейзлайн LightGBM LambdaRank (holdout или 5-fold CV)
│   └── train_ensemble.py              # Ансамбль (LGB/XGB/CatBoost QuerySoftMax+YetiRank/EGain) + бленд
└── tests/
    └── test_metrics.py                # Pure-Python unit-тесты для compute_ndcg_at_10
```

## Быстрый старт (VS Code + Google Colab + Google Drive)

1. Загрузите файлы соревнования (`train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `pack_submission.py`) на Google Drive в папку:
   `MyDrive/avito_bootcamp/DS Bootcamp Classic ML + LLM 27w1/`
2. Откройте `notebooks/01_colab_baseline.ipynb` (быстрый бейзлайн) или `notebooks/02_colab_full_pipeline.ipynb` (полный пайплайн) в VS Code, подключённом к ядру Google Colab (Tesla T4 GPU), или напрямую в Colab.
3. Ноутбуки выполняют всё по шагам:
   - устанавливают недостающие пакеты (`lightgbm` в бейзлайне; дополнительно `catboost`, `xgboost`, `transformers`, `sentencepiece` в полном пайплайне);
   - монтируют `/content/drive` и клонируют/обновляют репозиторий в `/content/bootcamp`;
   - в `02_colab_full_pipeline.ipynb` считают или подхватывают кэш эмбеддингов в `MyDrive/avito_bootcamp/cache/rubert_tiny2/`;
   - обучают модели, формируют предсказания на тесте и пакуют `submission-top10.txt` через `pack_submission.py`.
4. Готовые файлы сохраняются на Google Drive:
   - бейзлайн: `MyDrive/avito_bootcamp/outputs/baseline_lgb/{submission.csv,submission-top10.txt}`;
   - ансамбль: `MyDrive/avito_bootcamp/outputs/ensemble_lodo5/{submission.csv,submission-top10.txt,oof_preds.npz,test_preds.npz}`.

Содержимое `submission-top10.txt` передаётся на проверку в Stepik.

## Команды CLI

Установка зависимостей (для Colab/серверного окружения с полным набором библиотек):

```bash
pip install -r requirements.txt
```

### 1. Бейзлайн (`src.train_baseline`)

Режимы `--mode`: `holdout` (дни `0..3` -> день `4`) или `cv5` (5-fold Leave-One-Day-Out по дням `0..4`). Флаг `--skip-text` отключает расчёт лексических и BM25-признаков.

```bash
python -m src.train_baseline \
  --data-dir "DS Bootcamp Classic ML + LLM 27w1" \
  --out-dir outputs/baseline_lgb \
  --mode holdout
```

### 2. Эмбеддинги на T4 (`src.embed_t4`)

Кодирует уникальные `query` (`max_length=32`) и `title` (`max_length=48`) в FP16 и сохраняет `train_emb.npz` и `test_emb.npz` с тремя признаками (`emb_cos_qt`, `emb_cos_to_top_pctr`, `emb_cos_to_centroid`). Для моделей с `e5` в названии автоматически добавляются префиксы `query: ` и `passage: `.

```bash
python -m src.embed_t4 \
  --data-dir "DS Bootcamp Classic ML + LLM 27w1" \
  --out-dir cache/rubert_tiny2 \
  --model cointegrated/rubert-tiny2 \
  --batch-size 512
```

### 3. Cross-Encoder на Top-20 кандидатах (`src.cross_encoder_t4`)

Дообучает 5-fold LODO listwise Cross-Encoder (`cointegrated/rubert-tiny2`) на топ-20 кандидатах от v1 и сохраняет `train_ce.npz` и `test_ce.npz`.

```bash
python -m src.cross_encoder_t4 \
  --data-dir "DS Bootcamp Classic ML + LLM 27w1" \
  --v1-out-dir outputs/ensemble_lodo5 \
  --out-dir cache/ce_rubert_tiny2 \
  --cv lodo5
```

### 4. Ансамбль (`src.train_ensemble`)

Параметр `--cv`: `lodo5` (по умолчанию) или `holdout`. Через `--models` можно задать любое подмножество из `lgb_rank,xgb_rank,cb_rank,cb_yeti,xgb_egain,lgb_egain`; `--emb-dir`, `--extra-emb-dirs` и `--ce-dir` опциональны.

```bash
python -m src.train_ensemble \
  --data-dir "DS Bootcamp Classic ML + LLM 27w1" \
  --out-dir outputs/ensemble_v2 \
  --emb-dir cache/rubert_tiny2 \
  --extra-emb-dirs cache/me5_small \
  --ce-dir cache/ce_rubert_tiny2 \
  --cv lodo5
```

### 5. Локальные unit-тесты

Запускаются из корня репозитория без установки пакетов из `requirements.txt`:

```bash
python3 -m unittest discover -s tests
```

## Детали валидации и моделирования

- **Валидация**: используется 5-fold Leave-One-Day-Out по `day` (`0..4`) либо `holdout` на 4-м дне; сам признак `day` в обучение не передаётся.
- **Сдвиг истории пользователя в тесте**: в `test.csv.gz` (дни `8..12`) учтены только просмотры до старта тестового периода, поэтому сырые счётчики за 7 дней и `hours_since_view` смещены относительно `train`. Для сглаживания в `src/features.py` добавлены внутрипоисковые относительные признаки (включая `ulh_diff_search_min`) и доли просмотров.
- **Разница масштаба `train` и `test` в трансдуктивных признаках**: в `train` ~648k строк/день, в `test` ~196k (~3.3x меньше). В `src/transductive.py` частота показов `item_log_imp_rate` считается отдельно по сплиту с нормировкой на миллион строк (`(cnt - 1) / (N_split / 1e6)`), дополняется внутрипоисковыми сдвигами (`item_log_imp_diff_search`, `item_imp_pct_rank`), а `item_loo_mean_pctr` считается по `train+test` в режиме leave-one-out без текущей строки (`NaN` для единичных показов).
- **Согласование с линейным gain**: все ранкеры настроены под линейный `target` (`label_gain=[0, 1, 2, 3]` в `LGBMRanker`, `ndcg_exp_gain=False` в `XGBRanker`, `NDCG:top=10;type=Base` в `CatBoostRanker`).
- **Фильтрация нулевых выдач vs Expected Gain**: ранкеры (`lgb_rank`, `xgb_rank`, `cb_rank`) обучаются только на выдачах с `target > 0` (~32.9% поисков). Модель `lgb_egain` обучается на всех строках двумя бинарными классификаторами и оценивает ожидаемый линейный выигрыш `P(target >= 1) + 2 * P(target = 3)`.
- **Блендинг и память Colab**: прогнозы разных моделей сначала нормируются внутри каждого `search_id` через `within_search_zscore`, затем подбираются веса по точному OOF `NDCG@10` (одиночные модели + 400 случайных точек на симплексе). Для экономии CPU RAM в Colab данные грузятся в `float32`/`int32`, сырые таблицы освобождаются до обучения, а перед `pack_submission.py` нечисловые скоры заменяются на `0.0`.
