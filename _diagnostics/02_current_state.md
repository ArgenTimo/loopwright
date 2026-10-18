# 02 · Текущее состояние

> Пометки: `[ФАКТ]`, `[ВЫВОД]`, `[ДОПУЩЕНИЕ]`, `[ПРОБЕЛ]` — см. 01. Снимок на 2026-09-26, ветка `main` @ `eae84d0`.

## 1. Карта компонентов

Объём кода: `src/` ≈ 21 500 строк Python + ≈ 1 870 строк статического фронтенда. `tests/` ≈ 18 700 строк, 984 функции
`test_*` (с параметризацией в PROGRESS — 2030 прогонов). `[ФАКТ: wc -l; grep 'def test']`

| Компонент | Назначение | Статус | Качество | Источник |
|---|---|---|---|---|
| `engine/` (ctx, compositor, palette, periodic, sprite, render, export, preview) | Детерминированный рендер кадров 480×270 → 4K nearest, OKLab-квантизация, Bayer-дизеринг, параллельный рендер, ffmpeg | **работает** | высокое: mypy strict, property-тесты (hypothesis), golden-изображения | `src/loopwright/engine/`; PROGRESS M1 |
| `effects/` (21 эффект) | Библиотека слоёв: небо, звёзды, планета, дождь, туман, силуэты, вода, стекло, интерьер, пост-эффекты | **работает** | высокое: контрактные тесты на каждый эффект (чистота, замыкание цикла, детерминизм между процессами, перф-бюджет) | `src/loopwright/effects/`; `docs/EFFECTS.md`; PROGRESS M2 |
| `checks/` (visual V1–V14, static AST-скан, audio) | Автоматический контроль качества сцены | **работает** | высокое; пороги V8/V12 откалиброваны на одной golden-сцене (D-023) | `src/loopwright/checks/`; DECISIONS D-023 |
| `audio/` (sources, filters, tracks, master, assets, freesound, qc) | Потоковый синтез звука на 8 ч, мастеринг по LUFS, QC A0–A10 | **работает** | высокое: 8 ч за 861 с, RSS 288 МБ, −17.6 LUFS | PROGRESS M3 |
| `audio/freesound.py` | Загрузка CC0-записей | **частично**: работает только против фейка и записанных фикстур; реальный API не проверен (нет ключа) | среднее | PROGRESS M3 «Known issues» |
| `assets/audio/` | Библиотека CC0-записей + `manifest.jsonl` | **пусто**: каталог пуст, используются 10 процедурных встроенных ассетов | — | `ls assets/audio` → пусто; README:78 обещает manifest |
| `llm/` (bridge, roles, contracts) | Вызов `claude -p`, очистка окружения, таймауты, квоты, повтор при нарушении контракта | **работает** на реальном CLI | высокое; реальные квоты отработаны 3 раза | PROGRESS M4; D-027, D-041 |
| `prompts/*.j2` (7 ролей) | Инструкции ролям spec_writer, scene_author, scene_reviser, critic, dedup_judge, metadata_writer, ideator | **работает** | техническое качество высокое, **продуктовое — недостаточное**: ревизор за 3 раунда не поднимает оценку критика выше 6 | PROGRESS M4 «headline finding» |
| `pipeline/` (runner, stages, sandbox, db, review) | Машина состояний, возобновление, песочница, человеческий гейт | **работает** | высокое: тест kill -9 на 6 стадиях | PROGRESS M7 |
| `registry/` (dedup) | Защита от повторов концептов (MiniLM + LLM-судья) | **работает** | среднее: пороги калиброваны на небольшом наборе; MiniLM требует extra на ~5 ГБ | D-032, D-042 |
| `publish/` (thumbnail, metadata lint, youtube) | Упаковка и загрузка с возобновлением | **частично**: весь автомат состояний проверен на фейке; **реальной загрузки не было** | код высокого качества, но не проверен в бою | PROGRESS M6 «[ ] real upload» |
| `ui/` (FastAPI + SSE + vanilla JS) | Локальный интерфейс | **работает**, приёмка вручную с реальным CLI | среднее/высокое; нет проверки Host/Origin (см. 03) | PROGRESS M8; `src/loopwright/ui/app.py` |
| `cli.py` (`lw`) | 20+ команд | **работает** | высокое | README «The CLI» |
| `examples/orbital_observatory/` | Эталонная сцена, написанная при сборке | **работает**, оценка критика 8/10 | — | PROGRESS M2 |
| Аналитика YouTube, ранжирование концептов | v2 | **только задумано** | — | ARCHITECTURE §19 |
| Генерация музыки, bitmap-слой | — | **сознательно вне v1** | — | ARCHITECTURE §19 |

## 2. Архитектура

Однопроцессное локальное приложение. Веб-интерфейс и CLI — тонкие клиенты над общим конвейером и SQLite (WAL). LLM вызывается
как внешний процесс `claude -p` в каталоге задачи. Код, написанный LLM, живёт только в `jobs/<id>/` (инвариант 7). Перед
импортом он проходит AST-скан по белому списку импортов (`checks/static.py:21 ALLOWED_IMPORT_ROOTS`), затем загружается через
`importlib` (`engine/scene_loader.py:71`). После каждой роли git-песочница проверяет, что вне каталога задачи ничего не
изменилось, и помещает нарушения в карантин (D-031). `[ФАКТ]`

```mermaid
flowchart LR
  subgraph Operator
    UI[lw ui<br/>FastAPI + SSE + vanilla JS]
    CLI[lw CLI<br/>typer]
  end
  UI --> W[Worker<br/>1 активная задача, FIFO]
  CLI --> R
  W --> R[pipeline.runner<br/>машина состояний]
  R <--> DB[(SQLite<br/>jobs / events / registry / quota)]
  R --> B[llm.bridge<br/>claude -p, scrub env, pgroup kill]
  B --> CC[[claude CLI<br/>подписка владельца]]
  CC -->|пишет| J[jobs/&lt;id&gt;/spec.json, scene.py, audio.py]
  R --> SB[sandbox<br/>git-проверка + карантин]
  R --> CK[checks<br/>V1–V14, AST, A0–A10]
  CK --> E[engine + effects<br/>21 эффект, CPU pool]
  R --> A[audio engine<br/>потоковый FLAC + master]
  R --> REG[registry<br/>MiniLM + dedup_judge]
  R --> P[publish<br/>ffmpeg mux, thumbnail, lint]
  P --> YT[[YouTube Data API v3<br/>не проверено вживую]]
  A --> FS[[Freesound API<br/>не проверено вживую]]
```

Состояния задачи: `CREATED → SPEC → DEDUP → AUTHOR → CHECK → CRITIQUE → AUDIO → AUDIO_QC → METADATA → AWAITING_APPROVAL →
RENDERING → PACKAGED → UPLOADING → SCHEDULED`, плюс `WAITING_QUOTA`, `CANCELLED`, `FAILED`, `REJECTED`.
`[ФАКТ: ARCHITECTURE §11.1; события в data/loopwright.db]`

**Оценка архитектуры:** сильная для своей задачи. Инварианты сформулированы явно и защищены тестами, ответственность
разделена чётко, возобновление после сбоя сделано всерьёз. Слабое место — **визуальный язык жёстко задан моделью
«окно/апертура + горизонтальный параллакс»** (стеки `EXTERIOR_FAR/MID/NEAR, GLASS, INTERIOR, POST`). Сцены с видом сверху,
вращением камеры или перспективой выразить нельзя (см. §7 и 03, P-02). `[ФАКТ: ARCHITECTURE §3 «Stack», «Aperture»]` `[ВЫВОД, уверенность высокая]`

## 3. Стек и зависимости

| Зависимость | Версия (установлена) | Пометка |
|---|---|---|
| Python | 3.12 (жёстко `>=3.12,<3.13`) | ограничение сверху — со временем потребует миграции на 3.13+ `[ФАКТ: pyproject.toml]` |
| numpy / scipy / pillow / soundfile / pyloudnorm | numpy 2.5.3 | актуальные |
| pydantic 2 / typer / jinja2 | pydantic 2.13.5 | актуальные |
| fastapi / uvicorn / httpx | fastapi 0.141.1 | актуальные |
| sentence-transformers + torch (extra `dedup`) | 6.0.1 / 2.14.0 | **тяжёлая**: ≈ 5 ГБ установки (D-042); без неё дедупликация пропускает перефразированные дубли |
| google-api-python-client, google-auth-oauthlib (extra `youtube`) | — | нужна только для consent-flow (D-036) |
| ffmpeg с libx264 | системный 6.1.1 | внешняя системная зависимость |
| `claude` CLI | 2.1.283 | **ключевая внешняя зависимость**: формат вывода, флаги (`--tools ""`, `--allowedTools`), сообщения о лимитах разбираются парсером → хрупко к обновлениям CLI (03, P-05) |
| dev: pytest, hypothesis, ruff, mypy, psutil | — | актуальные |

Устаревших зависимостей нет: проекту 10 дней. Прогон тестов при аудите выдал 6 предупреждений об устаревании:
`starlette.testclient` + `httpx`, переименованный метод `get_sentence_embedding_dimension` (`registry/embed.py:246`),
class-scoped fixture в `tests/registry/test_embed.py`. Это ранние сигналы будущих поломок при обновлении. Extra `youtube`
не установлен (skip «No module named 'google_auth_oauthlib'»). `uv.lock` зафиксирован. `[ФАКТ: uv pip list; uv.lock]`

## 4. Тесты, CI/CD, инфраструктура, документация

- **Тесты.** Четыре уровня маркеров (`slow`, `golden`, `perf`, `external`), фейки вместо моков (`tests/fakes/fake_claude.py`,
  `fake_youtube.py`, `fake_freesound.py`). По PROGRESS последний полный прогон — **2030 passed, 24 skipped, 0 failed** за
  9 мин 16 с (2026-09-20). `[ФАКТ: docs/PROGRESS.md:7-12]` Быстрый уровень аудитор перезапустил 2026-09-26, результат — в
  `00_summary.md`. Тесты с реальными внешними сервисами (`external`) пропускаются всегда: 24 skip. `[ФАКТ]`
- **CI/CD.** Удалённого CI **нет** (нет `.github/workflows`). Роль CI выполняют `make ci` и Stop-хук Claude Code
  (`.claude/hooks/stop-gate.sh`), который гоняет быстрый уровень. `[ФАКТ: ls; Makefile; .claude/hooks]`
- **Инфраструктура.** Только локальная машина разработчика (8+ ядер, ~20 ГБ диска). Деплоя нет по замыслу. `[ФАКТ: README]`
- **Документация.** Очень подробная: ARCHITECTURE (872 строки), SCENE_AUTHORING (550), DECISIONS (42 решения),
  PROGRESS с доказательствами по каждому этапу, README с инструкцией. EFFECTS.md генерируется и проверяется (`--check`).
  Качество высокое, но есть расхождения (§6).
- **Секреты.** В `.gitignore` — `.env`, `client_secret*.json`, `youtube_token*.json`; secret-scan хук; D-038 запрещает тестам
  видеть реальные файлы учётных данных. `[ФАКТ]` `.claude/settings.json` тоже в `.gitignore`: конфигурация сборочного агента
  не версионируется. `[ФАКТ: .gitignore]`

## 5. Хронология активности

54 коммита, все в `main`, других веток нет. Активность — **5 дней за 6 календарных**. `[ФАКТ: git log]`

| Дата | Коммитов | Что сделано |
|---|---|---|
| 2026-09-16 | 19 | Спецификация, M0 (каркас), M1 (движок), M2 (21 эффект, golden-сцена до оценки 8) |
| 2026-09-17 | 7 | M3: аудиодвижок |
| 2026-09-19 | 13 | M3 закрыт (8 ч аудио), M4 (LLM-мост, конвейер), M5 (дедупликация), M7 частично |
| 2026-09-20 | 8 | M8 (UI), M6 (рендер, упаковка, загрузка на фейке), закрытие M7, «Status: complete» |
| 2026-09-21 | 7 | Приёмочный прогон 2 и честный вывод о качестве, ideator на реальном CLI, D-040–D-042 |
| 2026-09-22 → 26 | 0 | **Пауза.** В рабочей копии остались 2 незакоммиченные задачи от 2026-09-21 |

Практически весь код написан ИИ-агентом: в коммитах стоит `Co-Authored-By: Claude …`, в ARCHITECTURE указана аудитория «the LLM
agent that BUILDS Loopwright», упоминаются «agent in flight» и «M4 agent mid-work». `[ФАКТ: git show 7c6fa3f; ARCHITECTURE:3; commit 689c180]`

**Где остановилась работа.** Последнее действие 2026-09-21 20:55 (UTC): владелец запустил собственный запрос на русском языке
(«однообразное видео, вид сверху, дракон летит над ландшафтом, время от времени пролетая через облака…»). Задача
`20260921-scene-c62a` упёрлась в лимит подписки (ожидание 3 ч 10 мин), затем прошла SPEC и DEDUP и **была остановлена
вручную на AUTHOR через 11 минут** (`CANCELLED`, `cancelled_in: AUTHOR`). `[ФАКТ: data/loopwright.db events 3–22;
jobs/20260921-scene-c62a/input.json]` Каталог `scene/` пуст, хотя превью и `check.json` существуют. `[ФАКТ: ls]`
Почему код сцены не сохранился, по материалам не установить. `[ПРОБЕЛ]`

Превью этой задачи (`preview/contact.png`) показывает **не вид сверху**, а обычную горизонтальную панораму: горизонт,
полосы леса, звёздное небо; «дракон» — тёмный силуэт, похожий на самолёт. Цикл закрывается облаками, как просили.
`[ФАКТ: просмотр preview/contact.png; spec.json layers_plan — silhouette_band с direction left]` Это первая попытка
реального пользовательского сценария вне заранее заготовленных примеров, и **замысел пользователя не был реализован**. `[ВЫВОД, уверенность высокая]`

## 6. Расхождения документации и кода

| # | Документ говорит | Реальность | Источник |
|---|---|---|---|
| D1 | PROGRESS: «**Status: complete** — All eight milestones are closed» | DoD M6 («One real private scheduled upload succeeds») **не выполнен**; DoD M4 требует «3 different prompts with fake-free real CLI» — до AWAITING_APPROVAL дошли 2 разных запроса, третий был намеренным дублем для проверки дедупликации | PROGRESS:1-5, M6, M4; ARCHITECTURE §18 |
| D2 | PROGRESS M4: «acceptance run 3 … see M5» | В разделе M5 результат прогона 3 не описан; упоминание есть только в D-042 («DEDUP rejected the duplicate for real») | PROGRESS M5; DECISIONS D-042 |
| D3 | README:78 «assets/audio/ CC0 recordings + manifest.jsonl» | `assets/audio/` пуст, реальных записей нет | `ls assets/audio` |
| D4 | DECISIONS: номера решений уникальны | **Номера D-034…D-038 использованы дважды** (строки 144–180) | `docs/DECISIONS.md` |
| D5 | Формулировки D-037/D-041 («§10.2 said 6 and 4», «instead of §10.2's 12») | Сам §10.2 уже синхронизирован (30 / 20 / 10), расхождения нет — проверено | ARCHITECTURE:513-523 |
| D6 | M5 «Not verified: the MiniLM path (extra not installed)» | С 2026-09-21 extra установлен и стал путём по умолчанию (D-042); строка в PROGRESS устарела | PROGRESS M5; D-042 |
| D7 | Задача наблюдательной станции в БД: `title: "… (restored from evidence)"` | Задачу вставили в БД вручную из `docs/evidence`, это не реальный прогон; её `llm/` пуст | `data/loopwright.db` jobs; `ls jobs/…39ca/llm` |
| D8 | pyproject: extra `dedup` необязателен | D-042: «made the default it always was», без него перефразированные дубли пропускаются. Для качества extra фактически обязателен, но `uv sync` без флага его не ставит | pyproject.toml; D-042 |

## 7. Что проект умеет выражать визуально

21 эффект: `aperture_frame, bloom_lite, camera_sway, caustics, celestial_body, fog_band, glass_droplets, glass_reflection,
indicator_leds, interior_silhouettes, …, silhouette_band, rain_streaks, light_shafts, light_spill, point_lights, water_surface,
sky_gradient, starfield` и др. `[ФАКТ: docs/EFFECTS.md]` Все они ориентированы на композицию «вид из окна или на горизонт с
параллаксом». Спрайт-банк — 7 ASCII-спрайтов (спутник, кит, рыба, птица, стая, поезд, дирижабль). `[ФАКТ: assets/sprites/]`
Нет эффектов для вида сверху, тайловой прокрутки карты, персонажей с анимацией или смены ракурса. `[ВЫВОД]`
