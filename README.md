# Avito Bootcamp — Search Ads Ranking (NDCG@10)

Решение тестового задания по ранжированию объявлений в поиске Avito (метрика — средний `NDCG@10` по выдачам с действием, линейный вес `target` $\in \{0, 1, 3\}$).

## Структура проекта

- `src/metrics.py` — точная реализация метрики `NDCG@10` (сортировка по убыванию `score`, при равенстве — лексикографически меньший `item_id`, игнорирование выдач без `target > 0`).
- `src/features.py` — табличные, внутрипоисковые (rank / z-score / diff), shift-инвариантные, лексические и внутрипоисковые BM25-признаки (`float32`).
- `src/transductive.py` — leak-free агрегаты без таргета по `item_id`, `category`, `(category, location_id)` across train+test.
- `src/embed_t4.py` — расчёт семантических косинусных признаков `query`–`title` и контекста выдачи на GPU Tesla T4 (`cointegrated/rubert-tiny2`, FP16).
- `src/train_baseline.py` — быстрый бейзлайн на LightGBM `LambdaRank` (`label_gain=[0, 1, 2, 3]`).
- `src/train_ensemble.py` — 5-fold Leave-One-Day-Out обучение ансамбля (`LightGBM LambdaRank`, `XGBoost rank:ndcg`, `CatBoost QuerySoftMax`, `LightGBM Expected Gain`), подбор весов по OOF `NDCG@10` и упаковка ответа.
- `notebooks/01_colab_baseline.ipynb` — быстрый бейзлайн для VS Code + Colab.
- `notebooks/02_colab_full_pipeline.ipynb` — полный пайплайн (эмбеддинги на T4 + 4-модельный ансамбль).

## Запуск (VS Code + Colab + Google Drive)

1. Данные (`train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `pack_submission.py`) размещаются на Google Drive в `MyDrive/avito_bootcamp/DS Bootcamp Classic ML + LLM 27w1/`.
2. Откройте `notebooks/01_colab_baseline.ipynb` (для быстрого теста) или `notebooks/02_colab_full_pipeline.ipynb` (для полного решения) в VS Code и выберите ядро Google Colab (Tesla T4 GPU).
3. Ноутбук сам подтянет актуальный код из `https://github.com/andreykl28/bootcamp.git`, смонтирует Drive, обучит модели и сохранит `submission.csv` и `submission-top10.txt`.

## Локальный запуск (CLI)

```bash
pip install -r requirements.txt
python -m src.embed_t4 --data-dir "DS Bootcamp Classic ML + LLM 27w1" --out-dir cache/rubert_tiny2
python -m src.train_ensemble --data-dir "DS Bootcamp Classic ML + LLM 27w1" --out-dir outputs/ensemble --emb-dir cache/rubert_tiny2 --cv lodo5
```
