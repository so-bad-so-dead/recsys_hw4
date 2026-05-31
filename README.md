# HSE RecSys HW4 Kaggle Solution

Репозиторий содержит воспроизводимый pipeline для задачи рекомендаций top-20 товаров на пользователя с локальной time-based validation и финальным `submission.csv`.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Файлы `train.pq`, `items.pq`, `test_users.csv`, `sample_submission.csv` должны лежать в корне проекта. Основные параметры находятся в `configs/config.yaml`.

## Быстрый запуск

EDA:

```bash
python -m src.eda --config configs/config.yaml
```

Быстрый baseline без ranker и ALS:

```bash
python -m src.infer --config configs/config.yaml --no-ranker --disable-als --output submission_baseline.csv
```

Честная локальная validation с nested time split:

```bash
python -m src.train_ranker --config configs/config.yaml --mode validate
```

Обучение финального LightGBM ranker:

```bash
python -m src.train_ranker --config configs/config.yaml --mode final
```

Финальный inference:

```bash
python -m src.infer --config configs/config.yaml --output submission.csv
```

После inference скрипт проверяет, что в сабмите ровно 20 уникальных `item_id` на каждого пользователя из `test_users.csv`.

## Запуск в Colab

Положите весь проект и данные в Google Drive, например в `MyDrive/hw4`, затем откройте `notebooks/colab_full_pipeline.ipynb` в Colab и запустите все ячейки. Ноутбук копирует проект в быстрый локальный диск `/content/hw4`, ставит зависимости, запускает EDA, validation, final training и inference, а затем копирует `submission.csv` и `artifacts/` обратно в `MyDrive/hw4/colab_results/...`.

Для Colab есть отдельный конфиг:

```bash
python -m src.train_ranker --config configs/config_colab.yaml --mode validate
python -m src.train_ranker --config configs/config_colab.yaml --mode final
python -m src.infer --config configs/config_colab.yaml --output submission.csv
```

Он использует меньшие inference chunks и чуть более компактные candidates, чтобы снизить риск OOM.

## Запуск на Kaggle

Самый удобный вариант без копирования тяжёлых данных — использовать competition dataset прямо внутри Kaggle Notebook. В текущем Kaggle UI данные соревнований могут монтироваться по пути `/kaggle/input/competitions/hse-26-rec-sys-course-competition`; notebook также умеет искать папку автоматически. Для этого подготовлен автономный ноутбук:

```text
notebooks/kaggle_full_pipeline.ipynb
```

Как запустить:

1. Создайте новый Notebook на Kaggle.
2. Добавьте данные соревнования `hse-26-rec-sys-course-competition` через **Add data**.
3. Импортируйте или вставьте `notebooks/kaggle_full_pipeline.ipynb`.
4. Включите Accelerator/CPU по желанию; для текущего CPU-LightGBM pipeline важнее RAM, чем GPU.
5. Запустите все ячейки и после завершения сделайте **Save Version / Commit**.

Ноутбук сам разворачивает код проекта в `/kaggle/working/hw4_project`, читает данные из:

```text
/kaggle/input/hse-26-rec-sys-course-competition
```

и пишет финальный сабмит в:

```text
/kaggle/working/submission.csv
```

Для Kaggle используется отдельный конфиг:

```bash
python -m src.train_ranker --config configs/config_kaggle.yaml --mode validate
python -m src.train_ranker --config configs/config_kaggle.yaml --mode final
python -m src.infer --config configs/config_kaggle.yaml --output /kaggle/working/submission.csv
```

`implicit ALS` в Kaggle-конфиге выключен по умолчанию, потому что пакет `implicit` часто недоступен при выключенном интернете. Если интернет в Notebook разрешён, можно поставить `USE_ALS = True` в первой ячейке Kaggle notebook.

Если меняете исходники, пересоберите Kaggle notebook:

```bash
python3 scripts/make_kaggle_notebook.py
```

Для загрузки через Kaggle API можно использовать шаблон `kaggle/kernel-metadata.template.json`: скопируйте его в `kernel-metadata.json`, замените `<your-kaggle-username>` на свой username и выполните `kaggle kernels push`.

## Что реализовано

- Time-based split без leakage: все candidates/features для validation считаются только на прошлом.
- Локальный `NDCG@20` в `src/validation.py`.
- Candidate generation:
  - global/recent/purchased/rated popularity;
  - content candidates по `category_tags`, `author_ids`, `series_id`;
  - item-item co-occurrence по recent user histories;
  - user impression candidates;
  - optional implicit ALS candidates.
- Ranker:
  - LightGBM LambdaRank;
  - hard-negative sampling из сгенерированных кандидатов;
  - user/item/user-item/time/source/content/impression features.
- Chunked inference для `test_users.csv`.
- Артефакты сохраняются в `artifacts/`: метрики, модели, feature columns, validation predictions.

## Практичный порядок экспериментов

1. Запустить `src.eda`, проверить coverage, cold-start и качество `impressions`.
2. Запустить baseline без ALS/ranker, получить первый валидный сабмит.
3. Включить ALS в `config.yaml`, сравнить local validation и public LB.
4. Запустить `--mode validate`, смотреть `artifacts/validation_metrics.json`.
5. Тюнить candidate sizes, `filter_seen`, validation window и negative sampling.
6. После выбора настроек запустить `--mode final` и затем `src.infer`.

## Важные настройки

- `validation.valid_frac`: размер outer validation window.
- `validation.ranker_target_frac`: внутреннее окно для обучения ranker labels.
- `candidates.per_user_limit`: итоговый лимит кандидатов на пользователя.
- `candidates.inference_user_chunk_size`: размер чанка пользователей на inference.
- `candidates.filter_seen`: фильтровать уже виденные товары.
- `negative_sampling.max_negatives_per_user`: число hard negatives на пользователя.
- `submission.blend_ranker_weight`: вес ranker score в финальном blend.

Если не хватает памяти, сначала уменьшите `per_user_limit`, `popular_top_k`, `recent_top_k`, `content_top_items_per_entity`, `item2item_max_users` и `inference_user_chunk_size`.
