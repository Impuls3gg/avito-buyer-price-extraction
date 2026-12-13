# Avito Buyer Price Extraction

Проект по извлечению из переписки на Авито максимальной цены, которую покупатель готов заплатить.

## Запуск

Нужны Linux x86-64, [uv](https://docs.astral.sh/uv/) и GPU с поддержкой BF16. Эксперименты проводили на NVIDIA A100 (MIG 2g.20gb, 20 ГБ видеопамяти).

Поместите `train.csv`, `val.csv` и `test.csv` в `data/` и выполните команду из корня проекта.

```bash
bash run.sh
```

Скрипт создаст окружение, обучит модели и сохранит `runs/answer.csv`.

## Итоговое решение

[RuBERT](solution/01_rubert.ipynb) и регулярные выражения находят суммы в сообщениях покупателя. [CatBoost](solution/02_candidates.ipynb) ранжирует варианты. При расхождении с [RuModernBERT](solution/04_modernbert.ipynb) учитываем голос [Qwen3.5-4B](solution/06_qwen.ipynb).

[Qwen с QLoRA](solution/07_qlora.ipynb) выбирает цену или `NONE`. Для услуг [усредняем оценки](solution/08_services.ipynb) базовой и дообученной моделей, затем применяем [постобработку предсказаний](solution/09_answer.ipynb).

| Выборка | Goods | Realty | Services | Transport | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| val | 0,957 | 0,930 | 0,842 | 0,959 | **0,92199** |
| test | 0,964 | 0,951 | 0,822 | 0,958 | **0,92380** |

F1 считаем по точному совпадению текста цены. Пороги подбирали на val, поэтому локальная оценка может быть завышена. Для test обучили RuModernBERT на train и val вместе.

В категории услуг модель заменила верную цену на `NONE`, поэтому после [анализа ошибок](notebooks/10_calibration.ipynb) мы добавили проверку таких пропусков.

## Эксперименты

| Метод | Macro-F1 на val | Macro-F1 на test |
|---|---:|---:|
| [Регулярные выражения](notebooks/01_regex_baseline.ipynb) | 0,57587 | — |
| [CatBoost](notebooks/02_catboost_baseline.ipynb) | 0,79306 | — |
| [RuBERT](notebooks/03_rubert.ipynb) | 0,84418 | — |
| [Ранжирование кандидатов](notebooks/04_candidate_ranking.ipynb) | 0,87064 | — |
| [Ранжирование с cross-encoder](notebooks/05_cross_encoder.ipynb) | 0,87330 | — |
| [Уточнение границ цены](notebooks/06_span_refinement.ipynb) | 0,87413 | — |
| [RuModernBERT](notebooks/07_modernbert.ipynb) | 0,85913 | 0,88365 |
| [Голосование с Qwen](notebooks/08_qwen.ipynb) | 0,88024 | 0,89126 |
| [Qwen с QLoRA](notebooks/09_qlora.ipynb) | 0,90085 | 0,90810 |
| [Пороги по категориям и усреднение в услугах](notebooks/10_calibration.ipynb) | 0,91673 | 0,91913 |
| [Итоговое решение](solution/09_answer.ipynb) | **0,92199** | **0,92380** |
