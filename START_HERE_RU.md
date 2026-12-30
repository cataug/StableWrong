# StableWrong — запуск

## Сначала

Распаковать ZIP в /home/tahiti. Использовать уже существующее окружение RIFT/Forensics; не создавать отдельное окружение без необходимости. Не менять PyTorch на работающем сервере.

    cd /home/tahiti
    unzip -o StableWrong_ACL2027.zip
    cd StableWrong
    bash run.sh check
    ls -lah /home/tahiti/RIFT/models

Если имена папок отличаются, явно указать SW_QWEN, SW_MISTRAL, SW_GEMMA (см. README).

## Проверить

    bash run.sh mock
    python -m unittest discover -s tests -v

Это синтетический тест, не научный результат.

## Реальный smoke

    SW_PROFILE=smoke bash run.sh prepare
    SW_PROFILE=smoke bash run.sh generate
    SW_PROFILE=smoke bash run.sh verify
    SW_PROFILE=smoke bash run.sh online-semantic
    SW_PROFILE=smoke bash run.sh analyze

Последняя команда с online-semantic позволяет скачать вспомогательные энкодеры NLI и MPNet. Если они уже локально доступны, можно использовать semantic. Новые генеративные модели не нужны.

## Основной пилот: сначала quick

    export SW_PROFILE=quick
    mkdir -p logs
    nohup bash run.sh all > logs/quick.log 2>&1 &
    echo $! > logs/quick.pid

Отдельное окно:

    SW_PROFILE=quick bash run.sh status --watch 5

После успешного quick запустить пилот с температурными и промптовыми абляциями:

    export SW_PROFILE=pilot
    nohup bash run.sh all > logs/pilot.log 2>&1 &
    SW_PROFILE=pilot bash run.sh status --watch 5

Все результаты сохраняются в runs/<profile>; повторный запуск all в том же каталоге продолжает работу. Не запускать одновременно несколько процессов записи в один run. SQLite защищён блокировкой. Если в данный момент SpectralBudget и RIFT занимают VRAM, сначала убедиться, что есть место для модели (особенно Gemma 12B). Скрипт делит батчи при OOM, но не снижает точность и не подменяет модели автоматически.

## Размеры

smoke 1 080, quick 10 800, pilot 55 800, full 223 200 ответных генераций; сверху запросы верификатора и вычисления вспомогательных энкодеров. Это объём плана, не оценка времени выполнения.

## Что смотреть

- report/stability_quadrants.csv — устойчивые ошибки и четыре квадранта.
- report/matched_detection_metrics.csv — сравнения методов на одинаковых вопросах.
- report/paired_bootstrap.csv — доверительные интервалы разностей.
- report/calibration_metrics.csv — калибровка только на cal, оценка на test.
- report/paired_evidence_summary.csv — эффект доступа к источнику.
- report/threshold_sensitivity.csv — чувствительность к порогу стабильности.
- report/inference_cost.csv — количество LLM-токенов и вызовов.
- report/leave_dataset_out.csv — междатасетный перенос.
- report/manual_audit.csv — выборка для ручной проверки.
- report/figures — PDF и PNG.

Не интерпретировать несовпадение EM как безусловно подтверждённую галлюцинацию: необходима ручная проверка альтернативных формулировок. Основной режим меняет инструкции, а не формулировки самого вопроса. Отдельный скрипт propose_paraphrases.py создаёт кандидаты на настоящие перефразировки, требующие человеческого утверждения перед запуском. Подробнее в README.
