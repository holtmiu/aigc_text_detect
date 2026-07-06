# AIGC Text Detection Service

FastAPI backend for the AIGC text detection API. The current implementation uses
a stub detector by default, so local startup and tests do not download or load
real model files.

## Install

```bash
python -m pip install -r requirements.txt
```

## Run Tests

```bash
python -m pytest -q
```

## Start Service

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## API

Create a task:

```bash
curl -X POST http://127.0.0.1:8000/detect/text/create ^
  -H "Content-Type: application/json" ^
  -d "{\"texts\":[\"这是一段足够长的中文检测文本，用于验证接口。\",\"This is a long enough English paragraph for testing.\"]}"
```

Query a task:

```bash
curl "http://127.0.0.1:8000/detect/text?id=<task_id>"
```

List tasks:

```bash
curl http://127.0.0.1:8000/detect/text/list
```

## Environment Variables

Configuration is centralized in `app/config.py`.

| Variable | Default | Description |
| --- | --- | --- |
| `TEXT_DETECT_ZH_MODEL` | `chatgpt-detector-roberta-chinese` | Chinese detector model name or local path |
| `TEXT_DETECT_EN_MODEL` | `chatgpt-detector-roberta` | English/non-Chinese detector model name or local path |
| `TEXT_DETECT_MODEL_CACHE_DIR` | unset | Optional model cache directory |
| `TEXT_DETECT_DEVICE` | `auto` | Future model device selector |
| `TEXT_DETECT_LOCAL_FILES_ONLY` | `false` | Future model loading offline flag |
| `TEXT_DETECT_MIN_CHARS` | `20` | Minimum text length after trimming |
| `TEXT_DETECT_MAX_CHARS` | `5000` | Maximum text length after trimming |

## Detector Strategy

`StubTextDetector` is the default runtime detector and never downloads models.
`FakeTextDetector` is available for deterministic tests. `ModelDetector` keeps
the replacement point for future real model inference and exposes normalized
load options, but intentionally does not import `torch`, `transformers`, or load
model files in this build.
