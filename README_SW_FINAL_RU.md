# StableWrong V3 — финальный confirmatory пакет ACL 2027

Требуется существующий StableWrong с полным runs/full, V1 report (question_scores_all.csv и test_predictions.csv), существующим stablewrong/adaptive.py и patched CLI, а также общей очередью ~/acl_queue/jobs и ~/acl_queue/state. Пакет не заменяет исходный проект, не удаляет state, не убивает процессы, не создаёт вторую очередь и не перезаписывает runs/full/report.

## Старт

Сохранить ZIP в /home/tahiti. Выполнить:

```bash
cd /home/tahiti/StableWrong
unzip -o /home/tahiti/StableWrong_FINAL_ACL2027.zip
export SW_PYTHON=/home/tahiti/Forensics/.venv/bin/python
bash sw_final/run.sh start
```

Команда последовательно запускает CPU-анализ и подготовку (в текущем терминале с tee), затем регистрирует новые jobs в уже существующей очереди. Ничего не запускает на GPU напрямую. Можно раздельно:
```bash
bash sw_final/run.sh cpu
bash sw_final/run.sh queue
```

## Реальные данные

- Замораживаются две модели: Fusion Lite (NLL, token entropy, cross disagreement), Fusion Full (ещё exact disagreement и discrete entropy). Fit на старой calibration-выборке, на общем полном наборе признаков; никакого обучения на новых вопросах.
- 4 датасета × 150 новых вопросов (600), 6 условий dataset × condition, 3 модели, 6 генераций на target: 16 200 генераций, 5 400 на модель. Из всех доступных прежних runs исключаются item_id, group_id и нормализованный текст вопроса; по одному новому вопросу на группу. Это held-out within-benchmark, не гарантия отсутствия вопросов в других проектах или предобучении LLM.
- Если fingerprint датасета изменился, подготовка останавливается; нужен тот же кеш/ревизия. Если отсутствуют оригинальные pinned checkpoints, программа также останавливается.
- Первичная гипотеза: Lite > cross_disagree по AUROC среди stable >= .8 на matched complete-case cohort. 1000 парных кластерных bootstrap реплик по group_id внутри датасетов; общие веса для всех моделей/условий. Дополнительные сравнения описательные; сходство Lite и Full не доказывает эквивалентность.
- Два слепых стратифицированных аудита: original test (до 576 ответов), confirm (до 288), по стабильности и EM, модели, датасету, условию. До 864 ответов на судью. Judge включает reference answers, source context, но не имя оцениваемой модели, EM, стабильность или уверенность.
- Внешние семейства: Phi-4, Granite, OLMo, Llama (2–3 доступных семейства; Qwen/Mistral/Gemma не используются как судьи). Автоматическая оценка с reference — не человеческая разметка и не истинный gold. Ошибки судей могут коррелировать.
- Строгое большинство всей зафиксированной группы судей; при двух нужно согласие обоих. UNCERTAIN/INVALID/несогласие учитываются как unresolved; взвешенные нижняя/верхняя границы, не статистический CI. Cohen kappa (3 категории и binary), Fleiss kappa, Krippendorff alpha nominal, coverage; design-weighted AUROC/AP на resolved subset как дополнительная диагностика.

## Судьи и очередь

```bash
bash sw_final/run.sh discover
```

Если найдено меньше двух полных внешних checkpoints, confirm всё равно войдёт в очередь, аудит не будет поставлен до явной доступности моделей. Пути можно задать переменными SW_JUDGE_PHI4, SW_JUDGE_GRANITE, SW_JUDGE_OLMO, SW_JUDGE_LLAMA (директория с config.json, tokenizer_config.json, всеми weight shards). После этого повторить только queue. Скачивания в GPU jobs не выполняются. Roster фиксируется один раз; автоматически не меняется.

Порядок:
- 71/72/73_SWV3_Confirm: генераторы Mistral/Qwen/Gemma, порог 38000 MiB, свободная VRAM 60 секунд, adaptive batch с OOM backoff.
- 75_0_SWV3_Confirm_CPU: после 3 генераторов, анализ замороженными коэффициентами, confirm audit sample.
- 76–78_SWV3_Audit: по одному судье, после confirm CPU.
- 93_0_SWV3_Final_Audit_CPU: сводные метрики и рисунки, после всех судей.

CPU continuation jobs в общей очереди имеют порог 0 MiB и не используют GPU. Если планировщик выполняет jobs строго последовательно, на их короткое выполнение очередь GPU приостанавливается. Никаких изменений gpu_queue_acl_v2.sh.

## Мониторинг

```bash
cd /home/tahiti/StableWrong
bash sw_final/run.sh status
pgrep -af gpu_queue_acl_v2 || true
watch -n 10 'bash sw_final/run.sh status'
```

Детально генерации:
```bash
export SW_PROFILE=quick SW_RUN="$PWD/runs/confirmatory_v3"
export SW_PYTHON=/home/tahiti/Forensics/.venv/bin/python
export PYTHONPATH="$PWD/.compat:$PWD" PYTHONNOUSERSITE=1
bash run.sh status --watch 5
```

Сводка и файлы:
```bash
cat STATS/V3/REPORT.md
ls -lh STATS/V3/*READY.json FIGURES/V3/
ls -lh LOGS/SWV3*
```

При failed: сначала посмотреть соответствующий лог, устранить причину, затем отдельно согласовать сброс конкретного failed marker; пакет не очищает его сам. Существующие результаты в SQLite переиспользуются.

## Выходы

- STATS/V3/frozen_policy.json, confirm_plan.json: зафиксированный протокол.
- runs/confirmatory_v3: отдельная БД и held-out snapshot.
- STATS/V3/original_* и confirm_*: matched metrics, cost proxy, bootstrap, quadrants, coverage.
- STATS/V3/audit_*: judge reliability, coverage, weighted bounds, resolved-only detection.
- STATS/V3/*audit_key_PRIVATE.json и audit_judgments_joined_PRIVATE.csv: private IDs, strata/labels; не передавать судьям.
- STATS/V3/*audit_HUMAN_OPTIONAL.csv: пустые поля для будущей независимой человеческой разметки (никогда не заполняются LLM).
- FIGURES/V3/: PDF/PNG.
- CPU_READY.json, CONFIRM_READY.json, AUDIT_READY.json: проверяемые этапы завершения.
- Если нет matplotlib: расчёты продолжаются; для перерисовки из доступной plotting-среды:
```bash
export SW_PLOT_PYTHON=/home/tahiti/Malashin_Projects/.venv_a100/bin/python
bash sw_final/run.sh plot
```
Эта среда должна также иметь numpy/pandas/sklearn/matplotlib; если её нет, использовать другую совместимую.

## Проверки пакета

Пройдены синтаксическая проверка Python/Bash, software-only тест на синтетическом исходном run (26 460 генераций) и новом 864-generation confirm run, synthetic judge-result aggregation для 573 записей, проверка figures, симуляция регистрации jobs, зависимостей и повторной установки. Никаких реальных LLM выводов на синтетических данных не заявляется. Реальные HF caches, A100 и очередь пользователя недоступны для непосредственной проверки; GPU совместимость определяется локальными установленными весами и Transformers.
