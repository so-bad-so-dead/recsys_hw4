# HSE RecSys HW4 Kaggle Solution
## Запуск на Kaggle

Самый удобный вариант без копирования тяжёлых данных — использовать competition dataset прямо внутри Kaggle Notebook. В текущем Kaggle UI данные соревнований могут монтироваться по пути `/kaggle/input/competitions/hse-26-rec-sys-course-competition`; notebook также умеет искать папку автоматически. Для этого подготовлен автономный ноутбук:

```text
notebooks/kaggle_full_pipeline.ipynb
```

Как запустить:

1. Создайте новый Notebook на Kaggle.
2. Добавьте данные соревнования `hse-26-rec-sys-course-competition` через **Add data**.
3. Импортируйте или вставьте `notebooks/kaggle_full_pipeline.ipynb`.
4. Запустите все ячейки и после завершения сделайте **Save Version / Commit**.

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


Если не хватает памяти, сначала уменьшите `per_user_limit`, `popular_top_k`, `recent_top_k`, `content_top_items_per_entity`, `item2item_max_users` и `inference_user_chunk_size`.
