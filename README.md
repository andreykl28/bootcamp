# Avito Bootcamp — Search Ads Ranking (NDCG@10)

Решение тестового задания по ранжированию объявлений в поиске Avito (метрика — средний `NDCG@10` по выдачам с действием, линейный вес `target` $\in \{0, 1, 3\}$).

## Структура проекта

- `src/metrics.py` — точная реализация метрики `NDCG@10` (сортировка по убыванию `score`, при равенстве — лексикографически меньший `item_id`, игнорирование выдач без `target > 0`).
- `src/features.py` — генератор табличных, внутрипоисковых (rank / z-score / diff) и лексических (`query` vs `title`) признаков в `float32`.
- `src/train_baseline.py` — пайплайн обучения LightGBM `LambdaRank` (`label_gain=[0, 1, 2, 3]`), валидации (holdout по дню 4 или 5-fold Leave-One-Day-Out CV) и упаковки ответа.
- `notebooks/01_colab_baseline.ipynb` — ноутбук для запуска на Google Colab (в т.ч. через расширение Google Colab в VS Code), подтягивающий код из GitHub и данные с Google Drive.

## Быстрый старт (VS Code + Colab + Google Drive)

1. Загрузите папку с данными (`train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `pack_submission.py`) на Google Drive, например в `MyDrive/avito_bootcamp/data/`.
2. Откройте `notebooks/01_colab_baseline.ipynb` в VS Code, подключите ядро Google Colab (желательно с GPU T4 / High-RAM).
3. Укажите URL этого GitHub-репозитория в `REPO_URL` и путь к данным на Drive в `DATA_DIR`.
4. Запустите ячейки последовательно: на выходе получится `submission.csv` и упакованный `submission-top10.txt`.

## Локальный запуск (CLI)

```bash
pip install -r requirements.txt
python -m src.train_baseline \
  --data-dir "DS Bootcamp Classic ML + LLM 27w1" \
  --out-dir outputs/baseline_lgb \
  --mode holdout
```
