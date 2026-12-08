# Kokoro-RU TTS (Docker + FastAPI)

Легковесный Docker-сервер с OpenAI-совместимым API (`/v1/audio/speech`) для качественного русского синтеза речи на базе модели `kokoro-ru`. Работает на CPU.

## 🚀 Быстрый старт

Готовый образ публикуется в GHCR, самостоятельная сборка локально более не обязательна:

```bash
docker compose up -d
```

Всё описано в `docker-compose.yml` из репозитория: образ
`ghcr.io/xardbaiz/kokoro-ru-tts:latest`, порт `8003`, named volume
`kokoro-cache`, значения по умолчанию `ENABLED_VOICES=sveta` и `LOG_LEVEL=INFO`.

Собрать образ самостоятельно:

```bash
docker build -t kokoro-ru-tts .
```

## 🎙️ Голоса

В образ попадает только базовый набор (`CACHED_VOICES` в `prepare.py`).
Остальные голоса докачиваются с Hugging Face **при первом запуске** в кэш
`HF_HOME`, смонтированный как volume, поэтому размер образа от них не растёт.
Рабочий набор задаётся в рантайме, без пересборки, через `ENABLED_VOICES`:

```bash
ENABLED_VOICES=<голос1>,<голос2> docker compose up -d
```

Чтобы не указывать каждый раз, создайте рядом `.env`:

```dotenv
ENABLED_VOICES=<голос1>,<голос2>
LOG_LEVEL=INFO
# HF_TOKEN=hf_xxx   # необязательно, снижает риск rate-limit при докачке
```

| голос          | чекпоинт             | в образе                    |
|----------------|----------------------|-----------------------------|
| базовые голоса | `CACHED_CHECKPOINTS` | да                          |
| остальные      | `VOICE_CHECKPOINTS`  | нет (докачивается в volume) |

Первый старт с голосом не из базового набора дольше обычного: скачиваются
чекпоинт и voicepack. `/health` покажет `503 loading` с полем `stage`, пока
идёт скачивание. При последующих запусках файлы берутся из volume — сеть не
нужна (есть fallback на `local_files_only`).