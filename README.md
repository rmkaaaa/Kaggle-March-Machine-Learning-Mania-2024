# March Machine Learning Mania 2024

[Kaggle](https://www.kaggle.com/competitions/march-machine-learning-mania-2024/data)

How much does regular season form add to tournament seeds?

Что даёт статистика регулярного сезона сверх посева?

All results are local. No Kaggle submission was made.

Все результаты получены локально. Прогнозы на Kaggle не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

**2023 · Brier score 0.18792 · 126 games / 126 матчей**

The table averages game-level Brier scores across 2017–2019 and 2021–2022, giving each season equal weight. Each fit sees only earlier tournaments. Play-in opponents share a slot before the suffix. Removing these matchups avoids a calendar cutoff that misses some qualifiers. Win percentage alone added little to seeds. Margin and opponent win percentage improved the mean, though the latter hurt in 2021.

На каждом шаге обучение использует только предыдущие турниры. Сезоны 2017–2019 и 2021–2022 имеют равный вес. У участников отборочного матча совпадает код места без суффикса, поэтому исключаю эти игры по коду. Доля побед почти ничего не добавила к посеву. Разница очков и сила соперников улучшили средний результат, хотя в 2021 году учёт соперников помешал.

The 2023 test is separate (M 0.20828, W 0.16755). The final fit uses tournaments through 2023, then advances the more likely winner in each 2024 slot. Game-level error is a local proxy. This is a retrospective bracket reconstruction with the supplied final field.

Проверка на 2023 годе проведена отдельно (М 0,20828, Ж 0,16755). Для сеток 2024 года использую турниры по 2023 год включительно и итоговый состав из архива. В каждом матче дальше проходит фаворит. Оценка ошибки по матчам не измеряет качество всей сетки по правилам Kaggle.

| Trial / Опыт | Brier ↓ |
| --- | ---: |
| coin | 0.250000 |
| seeds | 0.178258 |
| record | 0.178358 |
| margin | 0.176700 |
| opponents | 0.175237 |
| holdout | 0.187916 |

## Reproduce / Повторить

Extract the linked competition archive into `data/`. Run with Python 3.12 from the repository root. The hashes identify the supplied snapshot. Later revisions may differ.

Распакуйте архив по ссылке в `data/`. Запускайте из корня проекта с Python 3.12. Контрольные суммы относятся к использованной версии архива и могут отличаться при обновлении данных.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_submission.py
diff trials.json output/trials.json
```

Local output / Локальные файлы — `output/submission.csv`, `output/trials.json`.

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
