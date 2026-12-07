# BlockBlastAI Lab

Локальная исследовательская платформа для обучения игровых нейросетей в физических головоломках. Первая целевая среда — Fruit Merge в Block Blast, запущенная на физическом Android-телефоне, подключённом по USB/ADB. Эмулятор остаётся опциональным устройством. Основное направление — Object Transformer, обучение с подкреплением и прогнозирование последствий действий.

**Текущая версия: 0.7.0 — Real Experience, экспериментальный агент.**

Реализованы наблюдение через ADB, локальный анализ кадров, обнаружение области игры и фруктов, распознавание текущего фрукта, очереди и счёта, межкадровый трекинг, небольшая обучаемая цветовая нейросеть. Это экспериментальный профиль, откалиброванный по нескольким изображениям; точность на независимых партиях не подтверждена. Добавлена самостоятельная абстрактная арена слияния частиц, две базовые стратегии, точные снимки состояния/RNG и структурированные повторы. Добавлены Object Transformer с политикой и оценкой состояния, имитационное обучение и PPO, проверяемые checkpoint и независимая оценка. Добавлен экспериментальный агент с замороженной нейросетью, планом без ввода по умолчанию и явно включаемым ограниченным ADB-вводом. Физический сброс и правила подтверждения перехода ещё требуют приёмки на телефоне. World Model запланирована; контур проверки опыта и офлайн-имитации реализован, реальная выборка и физическая приёмка пока не получены.

## Возможности v0.7.0

- **Реестр опыта:** `experience import/review/status`, проверка журналов и исходных PNG, SHA-256, ручной допуск, разделение подтверждённых, отклонённых и неопределённых ходов.
- **Офлайн-адаптация:** `experience adapt/evaluate`, отдельный каталог модели, независимые train/validation/test по устройствам или партиям; синтетика и реальные данные не смешиваются.
- **Sim-to-real:** `experience compare`, геометрическая калибровка по train и измерение ошибок переходов на test.
- **Финальная проверка:** `learn test`, закрепление поколения и seed, парные сравнения и доверительные интервалы.
- [Инструкция работы с опытом](docs/EXPERIENCE.md). Физический телефон и независимая реальная выборка по-прежнему нужны.

### Надёжность компьютерного зрения

- **Калибровка:** версионированный профиль, измерение нижнего якоря, распознавание чёрных внешних полос без растяжения полного кадра, координаты исходного PNG, причины отказа.
- **Трекинг:** допуски геометрии, восстановление ID после одного пропуска без дорисовывания объектов, сброс серии при неоднозначности или длинной паузе.
- **Проверка зрения:** манифест v2 с независимыми устройствами и партиями; офлайн-команда `vision evaluate` и метрики детекции, классов, OCR, очереди, покадрового допуска. Синтетические и реальные данные учитываются раздельно.
- **Безопасность:** новые профили с полосами только для наблюдения до физической приёмки; неизвестные перекрытия блокируют агентский ввод. [Подробнее](docs/VISION.md).


- **Восстановление после сбоя:** постоянный локальный барьер по serial, сверка старых session/status/JSONL, команда `agent recover` с отдельным явным подтверждением новой позиции. Неизвестный жест не воспроизводится.
- **Транспорт ADB:** для ввода нужен `transport_id` из актуальных Platform Tools, привязка к одному подключению, два запроса ADB на кадр вместо шести, прерывание локального клиента по STOP.
- **Измерения:** возраст кадра с начала захвата, отдельные задержки фокуса, PNG, анализа, решения, перепроверки, ввода и подтверждения в журнале.


- Исправлено склеивание соседних цифр OCR; неизвестный рекорд больше не блокирует агента при достоверном счёте.
- Подтверждение перехода требует допустимой последовательности попарных слияний; неизвестный исход не повторяется.
- Общая блокировка serial для процессов одного пользователя независимо от каталога данных; структурированные причины остановки и ненулевые коды ошибок.
- При критической остановке сохраняются фактический PNG и разметка, если диск позволяет; `--no-diagnostic-images` отключает это поведение.
- Матрица совместимости OpenCV/NumPy, новые регрессии и задачи дальнейшей разработки в [Issues](https://github.com/Onmaynec/BlockBlastAI-Lab/issues).

- Агент: определение активного пакета, стабильность значимых объектов, проверенный префикс очереди, геометрический фильтр, один сброс с проверкой результата, журнал/стоп и компактная панель.
- Диагностика конкретного блокирующего объекта, отдельные оценки класса/геометрии, сохранение исходного кадра и разметки при неготовности.
- Непрерывный PPO с периодической фиксированной валидацией, историей, выделением лучшего поколения, лимитами и без потери прогресса.
- Опциональный curriculum между эпизодами; автоматическое проверяемое lossless-сжатие старых checkpoint.
- Object Transformer (100 866 параметров), переменное число объектов, внимание к кандидатным действиям, BC, on-policy PPO и независимая оценка.
- CPU/CUDA, сохранение каждого поколения и оптимизатора/RNG, сжатые записи опыта; восстановление без перезаписи старых поколений.
- Одна автономная лабораторная арена: падение, столкновения, слияния, ограничение физического расчёта, награда и состояние.
- Воспроизводимые случайная и геометрическая стратегии; сравнение по одинаковым seed, отчёт и схематичные PNG, сохранение/возобновление и проверка повторов.
- Детектор кандидатов OpenCV + NumPy MLP, числовое OCR, JSON GameState, неизвестные экраны и предупреждения.
- Режимы анализа файла, живого кадра и ограниченной серии кадров; PNG-визуализация.
- Русскоязычный консольный интерфейс с JSON-режимом для интеграций.
- Обнаружение устройств ADB и явный выбор по serial при нескольких устройствах.
- Проверка подключения, захват PNG, контроль структуры, CRC и размера изображения; SHA-256 для идентификации кадра.
- Диагностика Python, CPU, диска, ADB и фактического вычисления PyTorch на CPU/CUDA при установленном PyTorch.
- Проверка преобразования нормализованных координат в пиксели без выполнения действий.
- Типизированная конфигурация TOML, структурированные журналы, отдельное хранение данных.

## Установка на Windows

Понадобятся Python 3.11 или новее, Git и для работы с телефоном — Android SDK Platform-Tools (ADB), USB-кабель с передачей данных. NumPy и OpenCV устанавливаются автоматически; PyTorch и CUDA пока не нужны.

В PowerShell:

```powershell
git clone https://github.com/Onmaynec/BlockBlastAI-Lab.git
cd BlockBlastAI-Lab
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\blockblast-ai.exe --help
.\.venv\Scripts\blockblast-ai.exe doctor
```

Если Python 3.12 отсутствует, используйте установленную совместимую версию (3.11 или новее) вместо `-3.12`. Активация виртуального окружения не требуется. После активации команды можно запускать сокращённо: `blockblast-ai doctor`.

На Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/blockblast-ai doctor
```

## Подключение телефона по USB (основной режим)

1. Включите отладку по USB в параметрах разработчика Android.
2. Подключите телефон своим USB-кабелем, разблокируйте его и подтвердите разрешение отладки для компьютера. Не включайте сетевой ADB без необходимости.
3. Если platform-tools находится внутри каталога проекта, выполните в PowerShell:

~~~powershell
$env:Path = "$(Resolve-Path .\platform-tools);$(Resolve-Path .\.venv\Scripts);$env:Path"
adb devices -l
blockblast-ai devices list
~~~

4. Откройте Fruit Merge в портретной ориентации; пока оставьте поле неподвижным:

~~~powershell
$serial = Read-Host "Введите serial телефона из списка"
blockblast-ai devices select --serial $serial
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
blockblast-ai vision inspect --save-frame ".\frame-$stamp.png" --overlay ".\vision-overlay-$stamp.png"
blockblast-ai vision watch --frames 5 --interval 0.6
~~~

Выбор сохраняется локально в каталоге данных, не в Git. При отключении телефона автоматического переключения на эмулятор не происходит. `devices selected` показывает выбор, `devices forget` сбрасывает его. Явный `--serial` переопределяет выбор для одной операции. Если нет сохранённого выбора и устройство ровно одно и готово, `--serial` можно опустить. Проверка `devices connect` не меняет настроек. Файл визуализации не перезаписывается; для следующих снимков выбирайте новое имя. Эмуляторы также поддерживаются универсальным ADB-адаптером, однако распознавание требует подходящего портретного профиля.

Обновление уже установленного проекта:

~~~powershell
git pull
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\blockblast-ai.exe --version
~~~

## Тренировочная арена без телефона

Арена — самостоятельная абстрактная модель с круглыми частицами, а не копия внешней игры. Она не требует ADB, GPU, игровых изображений или запущенного приложения. Движок и очки относятся только к лаборатории.

~~~powershell
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
blockblast-ai sim run --policy heuristic --seed 42 --steps 40 --save-snapshot ".\sim-data\state-$stamp.json" --replay ".\sim-data\replay-$stamp.json" --render ".\sim-data\arena-$stamp.png"
blockblast-ai sim replay --file ".\sim-data\replay-$stamp.json"
blockblast-ai sim run --resume ".\sim-data\state-$stamp.json" --steps 20
blockblast-ai sim compare --episodes 5 --turns 80 --seed 42 --output ".\sim-data\comparison-$stamp.json"
~~~

Число ходов эпизода по умолчанию 160; --steps позволяет приостановить незавершённый эпизод и продолжить из снимка. Из завершённой партии начинается новая, а не изменяется старый снимок. Файлы не перезаписываются. Случайная стратегия — `random`, геометрическая — `heuristic`. Подробности и ограничения: [арена и эксперименты](docs/SIMULATION.md).

## Обучение нейросети

Только для команд learn нужен PyTorch. Для CPU можно установить опциональные зависимости:

~~~powershell
.\.venv\Scripts\python.exe -m pip install "torch>=2.4,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[ml]"
~~~

Для NVIDIA выберите совместимую CUDA-сборку с [официальной страницы PyTorch](https://pytorch.org/get-started/locally/). На системе с уже подтверждённой поддержкой CUDA 13.4 доступна сборка для Windows Python 3.12:

~~~powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.15.0+cu134" --index-url https://download.pytorch.org/whl/cu134
blockblast-ai doctor
~~~

Создать первое поколение, обучиться на демонстрациях геометрической стратегии и выполнить PPO:

~~~powershell
blockblast-ai learn train --run-dir .\learning-data\main --device auto --updates 6
blockblast-ai learn status --run-dir .\learning-data\main
blockblast-ai learn evaluate --run-dir .\learning-data\main --episodes 5 --turns 80 --seed 1000100000
~~~

Продолжить именно этот запуск без повторного начального BC:

~~~powershell
blockblast-ai learn train --run-dir .\learning-data\main --resume --device auto --updates 20
~~~

При --device cuda CUDA обязательна, при auto проверяется и при недоступности выбирается CPU. Автопилот телефона не включается. Каждый завершённый этап атомарно публикует новое локальное поколение; Ctrl+C оставляет ранее опубликованное состояние. [Описание обучения и форматов](docs/LEARNING.md).

### Непрерывная лаборатория (существующий каталог)

~~~powershell
blockblast-ai learn loop --run-dir .\learning-data\main --device cuda --updates 20 --eval-every 5 --max-storage-mib 1024 --curriculum
blockblast-ai learn history --run-dir .\learning-data\main
~~~

`--updates 0` — работа до Ctrl+C или лимита; `--max-minutes` ограничивает время, `--min-free-mib` (1024 по умолчанию) сохраняет резерв свободного диска. `--max-storage-mib` — мягкий предел размера каталога, проверяемый между обновлениями; возможен выход на размер одного поколения. Лучшее оценённое поколение не подменяет latest, его можно отдельно оценить через `learn evaluate --generation N`. История показывает результаты валидации, а для финального сравнения используйте другой seed. Архивы прежних поколений доступны для восстановления, новый формат поддерживает checkpoint 0.4.0. Телефон не нужен.

~~~powershell
blockblast-ai learn compact --run-dir .\learning-data\main --keep-raw 3
blockblast-ai doctor --ml-timeout 300
~~~

## Экспериментальный агент на телефоне

Откройте Fruit Merge, подключите ранее авторизованный телефон по USB. Сначала проверьте состояние без ввода:

~~~powershell
blockblast-ai devices list
blockblast-ai agent inspect
blockblast-ai agent run --run-dir .\learning-data\main --generation best --device auto
~~~

Второй вызов агента по умолчанию только предлагает координаты. Для одного реального сброса — явное разрешение и пакет из проверенного осмотра:

~~~powershell
$probe = blockblast-ai --json agent inspect | ConvertFrom-Json
if ($probe.ready -eq $true) {
    blockblast-ai agent run --run-dir .\learning-data\main --generation best --device auto --package $probe.package --execute --steps 1 --save-frames
}
~~~

После успешной физической приёмки одного сброса можно указать `--steps 0` для автономной сессии. Ctrl+C и команда stop прекращают последующий ввод. При неизвестном результате повторное касание не выполняется; следующий `--execute` блокируется с кодом 8, даже если изменён каталог данных. После ручного осмотра телефона:

~~~powershell
blockblast-ai agent recover --session "ПУТЬ_ПРЕДЫДУЩЕЙ_СЕССИИ"
blockblast-ai agent recover --session "ПУТЬ_ПРЕДЫДУЩЕЙ_СЕССИИ" --acknowledge
~~~

Вторая команда проверяет три новые стабильные позиции одного устройства и пакета, сохраняет акт сверки и не отправляет жест. Старый ход не добавляется в число подтверждённых. Для следующего запуска требуется обычная новая команда `agent run`. По умолчанию tap, экспериментальный альтернативный жест `--gesture swipe` применяется только после ручной проверки отсутствия сброса. Не запускайте другие процессы ввода или касания во время работы агента. Неизвестный экран не приводит к автоматическому нажатию перезапуска, бонуса или рекламы. [Руководство агента](docs/AGENT.md).

## Команды

| Команда | Назначение |
|---|---|
| `blockblast-ai --version` | Версия приложения |
| `blockblast-ai doctor` | Отчёт о системе, подключении и вычислительной доступности |
| `blockblast-ai doctor --ml-timeout 300` | Диагностика с увеличенным таймаутом холодной загрузки CUDA |
| `blockblast-ai agent inspect --save-frame frame.png --overlay overlay.png` | Активный пакет, причина неготовности, кадр и разметка без ввода |
| `blockblast-ai agent run` | План; реальный ввод только с --execute и --package |
| `blockblast-ai agent recover --session PATH` | Состояние неопределённой сессии; `--acknowledge` после осмотра, без ввода |
| `blockblast-ai agent status / stop / panel` | Статус, остановка, компактная панель с --session |
| `blockblast-ai learn loop` | Длительное обучение существующего запуска |
| `blockblast-ai learn history` | История и лучшая фиксированная валидация |
| `blockblast-ai learn compact` | Сжатие старых checkpoint без потери байтов |
| `blockblast-ai doctor --skip-ml` | Быстрая диагностика без проверки PyTorch |
| `blockblast-ai devices list` | Состояния устройств |
| `blockblast-ai devices connect --serial SERIAL` | Проверка конкретного устройства |
| `blockblast-ai devices select --serial SERIAL` | Проверить и сохранить основной телефон |
| `blockblast-ai devices selected` | Показать выбор |
| `blockblast-ai devices forget` | Сбросить выбор |
| `blockblast-ai vision inspect --serial SERIAL` | Распознавание экрана; `--save-frame` сохраняет тот же исходный кадр; `--raw` — только проверка PNG |
| `blockblast-ai vision analyze --image frame.png --overlay overlay.png` | Анализ файла без ADB |
| `blockblast-ai vision watch --serial SERIAL --frames 5` | Ограниченное наблюдение с трекингом |
| `blockblast-ai vision train --manifest vision-data/manifest.json --output-model vision-data/model.json` | Локальное обучение цветовой головы |
| `blockblast-ai capture --serial SERIAL` | Запись кадра в каталог данных |
| `blockblast-ai learn train --run-dir learning-data/main --device auto` | BC + PPO |
| `blockblast-ai learn train --run-dir learning-data/main --resume` | Возобновление |
| `blockblast-ai learn status --run-dir learning-data/main` | Проверка поколения |
| `blockblast-ai learn evaluate --run-dir learning-data/main` | Независимая оценка |
| `blockblast-ai sim run --policy heuristic --seed 42` | Лабораторный эпизод без ADB |
| `blockblast-ai sim compare --episodes 5 --turns 80` | Парное сравнение стратегий |
| `blockblast-ai sim replay --file PATH` | Верификация повтора |
| `blockblast-ai sim inspect --snapshot PATH` | Чтение снимка |
| `blockblast-ai geometry --frame 1080 1920 --roi 100 200 800 1000 --point 0.5 0.75` | Перевод координат без ввода |

Глобальные параметры указываются до команды (если PATH не настроен, используйте полный путь к CLI):

```powershell
blockblast-ai --config configs/default.toml --json doctor
blockblast-ai --data-dir D:\BlockBlastAI-Data --json devices list
```

Успех — код 0; конфигурация/геометрия — 2; ADB — 3; PNG/запись кадра — 4; прочие ошибки ОС — 1; неопределённый ввод / необходимая сверка — 8; прерывание пользователем — 130. Диагностика возвращает 0 при успешно составленном отчёте даже при отсутствии ADB или PyTorch: проверяйте значения полей отчёта, а не только код возврата.

## Данные и конфигурация

По умолчанию данные записываются вне репозитория: `%LOCALAPPDATA%\BlockBlastAI-Lab` на Windows (при наличии LOCALAPPDATA) и `$XDG_DATA_HOME/BlockBlastAI-Lab` либо `~/.local/share/BlockBlastAI-Lab` на Linux. Файл TOML — [пример](configs/default.toml). Относительные пути в конфигурации разрешаются относительно её каталога; `--data-dir` относительно текущего каталога.

Журналы UTF-8 находятся в `logs`, снимки по умолчанию — в `captures`. Журнал содержит метаданные устройства и результаты команд, но не пиксели кадров. Не отправляйте снимки или журналы с личными данными в публичные Issues. Ротация пока ограничивает отдельный журнал процесса; для каталога обучения действуют мягкие лимиты и архивирование v0.5.0, уникальный опыт не удаляется. Снимки телефона и журналы не входят в квоту обучения.

## Проверки

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Тесты не требуют телефона, эмулятора или GPU. Проверка реального ADB и CUDA на пользовательском оборудовании проводится отдельно через `doctor`, `devices list`, `agent inspect` и один явный сброс. Агент по умолчанию работает без ввода. Приложение не изменяет APK, память игры или серверные данные, не использует бонусы и не обходит защиту. Используйте в разрешённых локальных игровых сессиях.

## Документация

- [Экспериментальный агент](docs/AGENT.md)
- [Приёмка v0.6.3](docs/ACCEPTANCE-v0.6.3.md)
- [Приёмка v0.6.2](docs/ACCEPTANCE-v0.6.2.md)
- [Приёмка v0.6.1](docs/ACCEPTANCE-v0.6.1.md)
- [Приёмка v0.6.0](docs/ACCEPTANCE-v0.6.0.md)
- [Обучение нейросети](docs/LEARNING.md)
- [Приёмка v0.4.0](docs/ACCEPTANCE-v0.4.0.md)
- [Приёмка v0.5.0](docs/ACCEPTANCE-v0.5.0.md)
- [Тренировочная арена](docs/SIMULATION.md)
- [Приёмка v0.3.0](docs/ACCEPTANCE-v0.3.0.md)
- [Распознавание и разметка](docs/VISION.md)
- [Приёмка v0.2.1](docs/ACCEPTANCE-v0.2.1.md)
- [Приёмка v0.2.0](docs/ACCEPTANCE-v0.2.0.md)
- [Архитектура и конфигурация](docs/ARCHITECTURE.md)
- [Дорожная карта](ROADMAP.md)
- [История версий](CHANGELOG.md)
- [Приёмка v0.1.0](docs/ACCEPTANCE-v0.1.0.md)

- [Приёмка v0.6.4](docs/ACCEPTANCE-v0.6.4.md)

- [Реальный опыт](docs/EXPERIENCE.md)
- [Приёмка v0.7.0](docs/ACCEPTANCE-v0.7.0.md)
