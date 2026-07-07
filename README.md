# AIGC Text Detection Service

FastAPI backend for the AIGC text detection API. The default backend is a stub
detector for local startup and tests. Set `TEXT_DETECT_BACKEND=model` in
deployment to load real HuggingFace sequence-classification models from
environment-configured paths.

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
| `TEXT_DETECT_BACKEND` | `stub` | `stub` for local checks, `model` for real model inference |
| `TEXT_DETECT_DEVICE` | `auto` | Model device selector: `auto`, `cpu`, `cuda`, or `cuda:0` |
| `TEXT_DETECT_REAL_LABEL` | `LABEL_0` | Model label treated as human/real text |
| `TEXT_DETECT_LOCAL_FILES_ONLY` | `false` | HuggingFace local-files-only loading flag |
| `TEXT_DETECT_MIN_CHARS` | `20` | Minimum text length after trimming |
| `TEXT_DETECT_MAX_CHARS` | `5000` | Maximum text length after trimming |

## Detector Strategy

`StubTextDetector` is the default runtime detector and never downloads models.
`FakeTextDetector` is available for deterministic tests. `ModelDetector` loads
separate Chinese and English HuggingFace sequence-classification models at
service startup when `TEXT_DETECT_BACKEND=model`.

For offline server deployment, point the model variables to local directories:

```bash
export TEXT_DETECT_BACKEND=model
export TEXT_DETECT_ZH_MODEL=/data/models/chatgpt-detector-roberta-chinese
export TEXT_DETECT_EN_MODEL=/data/models/chatgpt-detector-roberta
export TEXT_DETECT_MODEL_CACHE_DIR=/data/model-cache
export TEXT_DETECT_DEVICE=cuda:0
export TEXT_DETECT_LOCAL_FILES_ONLY=true
export TEXT_DETECT_REAL_LABEL=LABEL_0
```

If the deployed model uses the opposite label mapping, change
`TEXT_DETECT_REAL_LABEL` instead of modifying code. GPU servers may need a
CUDA-specific PyTorch wheel installed according to the server CUDA version.
