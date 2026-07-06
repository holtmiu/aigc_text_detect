# AIGC Text Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FastAPI service that implements the documented AIGC text detection endpoints with automatic language detection and model selection.

**Architecture:** The service exposes `/detect/text/create`, `/detect/text`, and `/detect/text/list`. Requests create in-memory async tasks processed through a detector abstraction; language selection and task state management are isolated so tests can run without downloading models. The first implementation uses `BackgroundTasks` and an in-memory store, which can later be replaced by a database and queue without changing the API contract.

**Tech Stack:** Python 3.14, FastAPI, Pydantic, pytest, httpx TestClient, transformers, torch.

---

## Current Context

The current directory contains only documentation:

- `斗象-接口文档.pdf`: existing image/audio/video API reference.
- `AIGC文本检测接口文档.md`: agreed text detection API contract.

There is no existing backend project in this directory, so this plan creates a minimal backend from scratch under `app/` and tests under `tests/`.

## File Structure

- Create: `requirements.txt` - runtime and test dependencies.
- Create: `app/__init__.py` - package marker.
- Create: `app/config.py` - environment-driven model names, cache path, device, offline mode, and validation limits.
- Create: `app/schemas.py` - API request and response models.
- Create: `app/language.py` - deterministic Chinese vs English language detection.
- Create: `app/task_store.py` - task lifecycle, timestamps, and status aggregation.
- Create: `app/detector.py` - detector interface plus Hugging Face implementation.
- Create: `app/main.py` - FastAPI routes and background processing.
- Create: `tests/test_language.py` - language detection tests.
- Create: `tests/test_task_store.py` - task status aggregation tests.
- Create: `tests/test_text_api.py` - API contract tests with fake detector.
- Create: `README.md` - local setup and run instructions.

---

### Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `app/__init__.py`
- Create: `README.md`

- [ ] **Step 1: Create dependency file**

Create `requirements.txt`:

```text
fastapi==0.116.1
uvicorn[standard]==0.35.0
pydantic==2.11.7
pytest==8.4.1
httpx==0.28.1
transformers==4.53.1
torch==2.7.1
```

- [ ] **Step 2: Create Python package marker**

Create `app/__init__.py`:

```python
"""AIGC text detection service."""
```

- [ ] **Step 3: Create README with local commands**

Create `README.md`:

````markdown
# AIGC 文本检测服务

## 安装依赖

```bash
python -m pip install -r requirements.txt
```

## 运行测试

```bash
pytest -q
```

## 启动服务

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 接口

- `POST /detect/text/create`
- `GET /detect/text?id={task_id}`
- `GET /detect/text/list`
````

- [ ] **Step 4: Install dependencies**

Run:

```bash
python -m pip install -r requirements.txt
```

Expected: command exits with code `0`.

- [ ] **Step 5: Run empty test suite**

Run:

```bash
pytest -q
```

Expected: pytest exits with code `5` and reports that no tests were collected. This is acceptable before test files exist.

- [ ] **Step 6: Commit scaffold if this directory is a git repository**

Run:

```bash
git status --short
```

Expected if git is not initialized: `fatal: not a git repository`. In that case, skip the commit. If git is initialized, run:

```bash
git add requirements.txt app/__init__.py README.md
git commit -m "chore: 初始化文本检测服务工程" -m "AI-Coding: true" -m "AI-Tool: TophantAI"
```

---

### Task 2: Schemas And Environment Configuration

**Files:**
- Create: `app/config.py`
- Create: `app/schemas.py`
- Create: `tests/test_schemas.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing schema and config tests**

Create `tests/test_schemas.py`:

```python
import pytest
from pydantic import ValidationError

from app.schemas import TextCreateRequest


def test_text_create_request_requires_non_empty_texts():
    with pytest.raises(ValidationError):
        TextCreateRequest(texts=[])


def test_text_create_request_rejects_blank_text_item():
    with pytest.raises(ValidationError):
        TextCreateRequest(texts=["   "])


def test_text_create_request_accepts_batch_texts():
    request = TextCreateRequest(texts=["这是一段中文文本。", "This is English text."])

    assert request.texts == ["这是一段中文文本。", "This is English text."]
```

Create `tests/test_config.py`:

```python
from app.config import Settings


def test_settings_use_documented_defaults():
    settings = Settings.from_env({})

    assert settings.min_text_chars == 20
    assert settings.max_text_chars == 5000
    assert settings.zh_model_name == "chatgpt-detector-roberta-chinese"
    assert settings.en_model_name == "chatgpt-detector-roberta"
    assert settings.model_cache_dir is None
    assert settings.device == "auto"
    assert settings.local_files_only is False


def test_settings_can_be_overridden_by_environment():
    settings = Settings.from_env(
        {
            "TEXT_DETECT_MIN_CHARS": "10",
            "TEXT_DETECT_MAX_CHARS": "3000",
            "TEXT_DETECT_ZH_MODEL": "D:/models/zh-detector",
            "TEXT_DETECT_EN_MODEL": "D:/models/en-detector",
            "TEXT_DETECT_MODEL_CACHE_DIR": "D:/hf-cache",
            "TEXT_DETECT_DEVICE": "cpu",
            "TEXT_DETECT_LOCAL_FILES_ONLY": "true",
        }
    )

    assert settings.min_text_chars == 10
    assert settings.max_text_chars == 3000
    assert settings.zh_model_name == "D:/models/zh-detector"
    assert settings.en_model_name == "D:/models/en-detector"
    assert settings.model_cache_dir == "D:/hf-cache"
    assert settings.device == "cpu"
    assert settings.local_files_only is True
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_schemas.py tests/test_config.py -q
```

Expected: FAIL with `ModuleNotFoundError` or import error for `app.schemas` or `app.config`.

- [ ] **Step 3: Add configuration**

Create `app/config.py`:

```python
from collections.abc import Mapping
import os

from pydantic import BaseModel


class Settings(BaseModel):
    min_text_chars: int = 20
    max_text_chars: int = 5000
    zh_model_name: str = "chatgpt-detector-roberta-chinese"
    en_model_name: str = "chatgpt-detector-roberta"
    model_cache_dir: str | None = None
    device: str = "auto"
    local_files_only: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        return cls(
            min_text_chars=int(source.get("TEXT_DETECT_MIN_CHARS", "20")),
            max_text_chars=int(source.get("TEXT_DETECT_MAX_CHARS", "5000")),
            zh_model_name=source.get("TEXT_DETECT_ZH_MODEL", "chatgpt-detector-roberta-chinese"),
            en_model_name=source.get("TEXT_DETECT_EN_MODEL", "chatgpt-detector-roberta"),
            model_cache_dir=source.get("TEXT_DETECT_MODEL_CACHE_DIR") or None,
            device=source.get("TEXT_DETECT_DEVICE", "auto"),
            local_files_only=source.get("TEXT_DETECT_LOCAL_FILES_ONLY", "false").lower() in {"1", "true", "yes", "on"},
        )


settings = Settings.from_env()
```

- [ ] **Step 4: Add Pydantic schemas**

Create `app/schemas.py`:

```python
from typing import Literal

from pydantic import BaseModel, Field, field_validator


TaskStatus = Literal["pending", "completed", "partial", "failed"]
ItemStatus = Literal["success", "failed"]


class TextCreateRequest(BaseModel):
    texts: list[str] = Field(min_length=1)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, texts: list[str]) -> list[str]:
        normalized = [text.strip() for text in texts]
        if any(text == "" for text in normalized):
            raise ValueError("text is empty")
        return normalized


class TextCreateResponse(BaseModel):
    task_id: str


class TextSuccessResult(BaseModel):
    index: int
    status: Literal["success"] = "success"
    is_real: bool
    confidence: float
    detected_language: Literal["zh", "en"]
    model_used: str


class TextFailedResult(BaseModel):
    index: int
    status: Literal["failed"] = "failed"
    error: str


TextResult = TextSuccessResult | TextFailedResult


class TextTaskResponse(BaseModel):
    task_id: str
    status: TaskStatus
    results: list[TextResult] | None = None
    error: str | None = None
    created_at: str
    finish_at: str | None = None


class TextTaskListItem(BaseModel):
    task_id: str
    status: TaskStatus
    created_at: str
    finish_at: str | None = None
    error: str | None = None
```

- [ ] **Step 5: Run schema tests**

Run:

```bash
pytest tests/test_schemas.py tests/test_config.py -q
```

Expected: `5 passed`.

- [ ] **Step 6: Commit schemas**

If git is initialized, run:

```bash
git add app/config.py app/schemas.py tests/test_schemas.py tests/test_config.py
git commit -m "feat: 定义文本检测接口模型和环境配置" -m "AI-Coding: true" -m "AI-Tool: TophantAI"
```

---

### Task 3: Language Detection

**Files:**
- Create: `app/language.py`
- Create: `tests/test_language.py`

- [ ] **Step 1: Write failing language tests**

Create `tests/test_language.py`:

```python
from app.language import detect_language


def test_detect_language_returns_zh_when_text_contains_chinese():
    assert detect_language("这是一段用于检测的中文文本。") == "zh"


def test_detect_language_returns_en_for_english_text():
    assert detect_language("This paragraph is written in English.") == "en"


def test_detect_language_returns_zh_for_mixed_text_with_chinese():
    assert detect_language("这段 text contains both 中文 and English.") == "zh"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_language.py -q
```

Expected: FAIL with import error for `app.language`.

- [ ] **Step 3: Implement language detection**

Create `app/language.py`:

```python
import re
from typing import Literal


Language = Literal["zh", "en"]
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def detect_language(text: str) -> Language:
    if _CHINESE_RE.search(text):
        return "zh"
    return "en"
```

- [ ] **Step 4: Run language tests**

Run:

```bash
pytest tests/test_language.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Commit language detection**

If git is initialized, run:

```bash
git add app/language.py tests/test_language.py
git commit -m "feat: 添加文本语言自动识别" -m "AI-Coding: true" -m "AI-Tool: TophantAI"
```

---

### Task 4: Task Store And Status Aggregation

**Files:**
- Create: `app/task_store.py`
- Create: `tests/test_task_store.py`

- [ ] **Step 1: Write failing task store tests**

Create `tests/test_task_store.py`:

```python
from app.task_store import TaskStore


def test_create_task_starts_pending_with_null_results():
    store = TaskStore()

    task = store.create(["text one", "text two"])

    assert task["status"] == "pending"
    assert task["results"] is None
    assert task["created_at"].endswith("Z")


def test_complete_task_when_all_items_success():
    store = TaskStore()
    task = store.create(["text"])

    store.finish(
        task["task_id"],
        [{"index": 0, "status": "success", "is_real": True, "confidence": 0.9, "detected_language": "en", "model_used": "chatgpt-detector-roberta"}],
    )

    saved = store.get(task["task_id"])
    assert saved["status"] == "completed"
    assert saved["finish_at"].endswith("Z")


def test_partial_task_when_success_and_failure_mix():
    store = TaskStore()
    task = store.create(["ok", "bad"])

    store.finish(
        task["task_id"],
        [
            {"index": 0, "status": "success", "is_real": True, "confidence": 0.9, "detected_language": "en", "model_used": "chatgpt-detector-roberta"},
            {"index": 1, "status": "failed", "error": "text too short"},
        ],
    )

    assert store.get(task["task_id"])["status"] == "partial"


def test_failed_task_when_all_items_failed():
    store = TaskStore()
    task = store.create(["bad"])

    store.finish(task["task_id"], [{"index": 0, "status": "failed", "error": "text too short"}])

    assert store.get(task["task_id"])["status"] == "failed"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_task_store.py -q
```

Expected: FAIL with import error for `app.task_store`.

- [ ] **Step 3: Implement task store**

Create `app/task_store.py`:

```python
from datetime import UTC, datetime
from threading import Lock
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class TaskStore:
    def __init__(self) -> None:
        self._tasks: dict[str, dict] = {}
        self._lock = Lock()

    def create(self, texts: list[str]) -> dict:
        task_id = uuid4().hex
        task = {
            "task_id": task_id,
            "texts": texts,
            "status": "pending",
            "results": None,
            "created_at": utc_now(),
        }
        with self._lock:
            self._tasks[task_id] = task
        return self.public_task(task)

    def get(self, task_id: str) -> dict | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return self.public_task(task) if task else None

    def list(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "task_id": task["task_id"],
                    "status": task["status"],
                    "created_at": task["created_at"],
                    **({"finish_at": task["finish_at"]} if "finish_at" in task else {}),
                    **({"error": task["error"]} if "error" in task else {}),
                }
                for task in self._tasks.values()
            ]

    def fail_parameters(self, task_id: str, error: str) -> None:
        with self._lock:
            task = self._tasks[task_id]
            task["status"] = "failed"
            task["results"] = None
            task["error"] = error
            task["finish_at"] = utc_now()

    def finish(self, task_id: str, results: list[dict]) -> None:
        success_count = sum(1 for item in results if item["status"] == "success")
        failed_count = sum(1 for item in results if item["status"] == "failed")
        if success_count and failed_count:
            status = "partial"
        elif failed_count and not success_count:
            status = "failed"
        else:
            status = "completed"

        with self._lock:
            task = self._tasks[task_id]
            task["status"] = status
            task["results"] = results
            task["finish_at"] = utc_now()

    @staticmethod
    def public_task(task: dict | None) -> dict | None:
        if task is None:
            return None
        return {key: value for key, value in task.items() if key != "texts"}
```

- [ ] **Step 4: Run task store tests**

Run:

```bash
pytest tests/test_task_store.py -q
```

Expected: `4 passed`.

- [ ] **Step 5: Commit task store**

If git is initialized, run:

```bash
git add app/task_store.py tests/test_task_store.py
git commit -m "feat: 添加文本检测任务状态存储" -m "AI-Coding: true" -m "AI-Tool: TophantAI"
```

---

### Task 5: Detector Abstraction And Environment-Based Model Loading

**Files:**
- Create: `app/detector.py`
- Create: `tests/test_detector.py`

- [ ] **Step 1: Write failing detector tests**

Create `tests/test_detector.py`:

```python
from app.config import Settings
from app.detector import DetectorResult, FakeTextDetector, build_model_load_kwargs, resolve_pipeline_device, select_model_name


def test_select_model_name_uses_chinese_model_for_zh():
    settings = Settings.from_env({})

    assert select_model_name("zh", settings) == "chatgpt-detector-roberta-chinese"


def test_select_model_name_uses_english_model_for_en():
    settings = Settings.from_env({})

    assert select_model_name("en", settings) == "chatgpt-detector-roberta"


def test_fake_detector_returns_stable_result():
    detector = FakeTextDetector(Settings.from_env({}))

    result = detector.predict("这是一段测试文本。", "zh")

    assert isinstance(result, DetectorResult)
    assert result.model_used == "chatgpt-detector-roberta-chinese"
    assert 0 <= result.confidence <= 1


def test_build_model_load_kwargs_uses_cache_and_offline_settings():
    settings = Settings.from_env(
        {
            "TEXT_DETECT_MODEL_CACHE_DIR": "D:/hf-cache",
            "TEXT_DETECT_LOCAL_FILES_ONLY": "true",
        }
    )

    assert build_model_load_kwargs(settings) == {
        "cache_dir": "D:/hf-cache",
        "local_files_only": True,
    }


def test_resolve_pipeline_device_maps_auto_and_cpu_to_minus_one():
    assert resolve_pipeline_device("auto") == -1
    assert resolve_pipeline_device("cpu") == -1
    assert resolve_pipeline_device("0") == 0
    assert resolve_pipeline_device("cuda") == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_detector.py -q
```

Expected: FAIL with import error for `app.detector`.

- [ ] **Step 3: Implement detector abstraction**

Create `app/detector.py`:

```python
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from app.config import Settings, settings
from app.language import Language


@dataclass(frozen=True)
class DetectorResult:
    is_real: bool
    confidence: float
    model_used: str


class TextDetector(Protocol):
    def predict(self, text: str, language: Language) -> DetectorResult:
        ...


def select_model_name(language: Language, runtime_settings: Settings = settings) -> str:
    if language == "zh":
        return runtime_settings.zh_model_name
    return runtime_settings.en_model_name


def build_model_load_kwargs(runtime_settings: Settings) -> dict:
    kwargs = {"local_files_only": runtime_settings.local_files_only}
    if runtime_settings.model_cache_dir:
        kwargs["cache_dir"] = runtime_settings.model_cache_dir
    return kwargs


def resolve_pipeline_device(device: str) -> int:
    normalized = device.strip().lower()
    if normalized in {"auto", "cpu"}:
        return -1
    if normalized == "cuda":
        return 0
    return int(normalized)


class FakeTextDetector:
    def __init__(self, runtime_settings: Settings = settings) -> None:
        self._settings = runtime_settings

    def predict(self, text: str, language: Language) -> DetectorResult:
        model_name = select_model_name(language, self._settings)
        is_real = len(text.strip()) % 2 == 0
        return DetectorResult(is_real=is_real, confidence=0.9, model_used=model_name)


class HuggingFaceTextDetector:
    def __init__(self, runtime_settings: Settings = settings) -> None:
        self._settings = runtime_settings

    def predict(self, text: str, language: Language) -> DetectorResult:
        model_name = select_model_name(language, self._settings)
        classifier = _load_classifier(
            model_name,
            self._settings.model_cache_dir,
            self._settings.local_files_only,
            self._settings.device,
        )
        prediction = classifier(text, truncation=True, max_length=512)[0]
        label = str(prediction["label"]).lower()
        score = float(prediction["score"])
        is_real = "real" in label or "human" in label or label in {"label_0", "0"}
        return DetectorResult(is_real=is_real, confidence=score, model_used=model_name)


@lru_cache(maxsize=2)
def _load_classifier(model_name: str, cache_dir: str | None, local_files_only: bool, device: str):
    runtime_settings = Settings(
        model_cache_dir=cache_dir,
        local_files_only=local_files_only,
        device=device,
    )
    load_kwargs = build_model_load_kwargs(runtime_settings)
    tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=resolve_pipeline_device(device),
    )
```

- [ ] **Step 4: Run detector tests**

Run:

```bash
pytest tests/test_detector.py -q
```

Expected: `5 passed`.

- [ ] **Step 5: Commit detector layer**

If git is initialized, run:

```bash
git add app/detector.py tests/test_detector.py
git commit -m "feat: 添加文本检测模型选择层" -m "AI-Coding: true" -m "AI-Tool: TophantAI"
```

---

### Task 6: FastAPI Routes And Background Processing

**Files:**
- Create: `app/main.py`
- Create: `tests/test_text_api.py`

- [ ] **Step 1: Write failing API tests**

Create `tests/test_text_api.py`:

```python
from fastapi.testclient import TestClient

from app.detector import FakeTextDetector
from app.main import create_app


def build_client() -> TestClient:
    app = create_app(detector=FakeTextDetector())
    return TestClient(app)


def test_create_text_task_returns_task_id():
    client = build_client()

    response = client.post("/detect/text/create", json={"texts": ["这是一段足够长的中文测试文本。"]})

    assert response.status_code == 200
    assert "task_id" in response.json()


def test_create_text_task_rejects_missing_texts():
    client = build_client()

    response = client.post("/detect/text/create", json={})

    assert response.status_code == 400
    assert response.json() == {"error": "texts is required"}


def test_query_completed_text_task():
    client = build_client()
    created = client.post(
        "/detect/text/create",
        json={"texts": ["这是一段足够长的中文测试文本。", "This is a long enough English paragraph for testing."]},
    ).json()

    response = client.get(f"/detect/text?id={created['task_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["results"][0]["detected_language"] == "zh"
    assert body["results"][0]["model_used"] == "chatgpt-detector-roberta-chinese"
    assert body["results"][1]["detected_language"] == "en"
    assert body["results"][1]["model_used"] == "chatgpt-detector-roberta"


def test_query_unknown_task_returns_error():
    client = build_client()

    response = client.get("/detect/text?id=missing")

    assert response.status_code == 404
    assert response.json() == {"error": "task not found"}


def test_list_text_tasks_returns_created_task():
    client = build_client()
    client.post("/detect/text/create", json={"texts": ["这是一段足够长的中文测试文本。"]})

    response = client.get("/detect/text/list")

    assert response.status_code == 200
    assert response.json()[0]["status"] == "completed"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_text_api.py -q
```

Expected: FAIL with import error for `app.main`.

- [ ] **Step 3: Implement FastAPI app**

Create `app/main.py`:

```python
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.config import settings
from app.detector import HuggingFaceTextDetector, TextDetector
from app.language import detect_language
from app.schemas import TextCreateRequest
from app.task_store import TaskStore


def create_app(detector: TextDetector | None = None) -> FastAPI:
    app = FastAPI(title="AIGC Text Detection API")
    app.state.store = TaskStore()
    app.state.detector = detector or HuggingFaceTextDetector()

    @app.post("/detect/text/create")
    def create_text_task(request: Request, background_tasks: BackgroundTasks, payload: dict):
        try:
            parsed = TextCreateRequest.model_validate(payload)
        except ValidationError as exc:
            first_error = exc.errors()[0]
            if first_error["loc"] == ("texts",) and first_error["type"] == "missing":
                return JSONResponse(status_code=400, content={"error": "texts is required"})
            return JSONResponse(status_code=400, content={"error": str(first_error["msg"])})

        task = request.app.state.store.create(parsed.texts)
        background_tasks.add_task(process_text_task, request.app.state.store, request.app.state.detector, task["task_id"], parsed.texts)
        return {"task_id": task["task_id"]}

    @app.get("/detect/text")
    def get_text_task(request: Request, id: str):
        task = request.app.state.store.get(id)
        if task is None:
            return JSONResponse(status_code=404, content={"error": "task not found"})
        return task

    @app.get("/detect/text/list")
    def list_text_tasks(request: Request):
        return request.app.state.store.list()

    return app


def process_text_task(store: TaskStore, detector: TextDetector, task_id: str, texts: list[str]) -> None:
    results: list[dict] = []
    for index, text in enumerate(texts):
        normalized = text.strip()
        if len(normalized) < settings.min_text_chars:
            results.append({"index": index, "status": "failed", "error": "text too short"})
            continue
        if len(normalized) > settings.max_text_chars:
            results.append({"index": index, "status": "failed", "error": "text too long"})
            continue

        language = detect_language(normalized)
        prediction = detector.predict(normalized, language)
        results.append(
            {
                "index": index,
                "status": "success",
                "is_real": prediction.is_real,
                "confidence": prediction.confidence,
                "detected_language": language,
                "model_used": prediction.model_used,
            }
        )

    store.finish(task_id, results)


app = create_app()
```

- [ ] **Step 4: Run API tests**

Run:

```bash
pytest tests/test_text_api.py -q
```

Expected: `5 passed`.

- [ ] **Step 5: Run full test suite**

Run:

```bash
pytest -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit API routes**

If git is initialized, run:

```bash
git add app/main.py tests/test_text_api.py
git commit -m "feat: 实现文本检测接口" -m "AI-Coding: true" -m "AI-Tool: TophantAI"
```

---

### Task 7: Manual Verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Start the server**

Run:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Expected: server starts and logs that it is running on `http://127.0.0.1:8000`.

- [ ] **Step 2: Submit a text detection task**

In a second terminal, run:

```bash
curl -X POST http://127.0.0.1:8000/detect/text/create ^
  -H "Content-Type: application/json" ^
  -d "{\"texts\":[\"这是一段足够长的中文测试文本，用于验证接口是否正常工作。\",\"This is a long enough English paragraph used to verify that the API works correctly.\"]}"
```

Expected:

```json
{"task_id":"<generated-task-id>"}
```

- [ ] **Step 3: Query the task**

Run:

```bash
curl "http://127.0.0.1:8000/detect/text?id=<generated-task-id>"
```

Expected response shape:

```json
{
  "task_id": "<generated-task-id>",
  "status": "completed",
  "results": [
    {
      "index": 0,
      "status": "success",
      "is_real": true,
      "confidence": 0.93,
      "detected_language": "zh",
      "model_used": "chatgpt-detector-roberta-chinese"
    },
    {
      "index": 1,
      "status": "success",
      "is_real": false,
      "confidence": 0.88,
      "detected_language": "en",
      "model_used": "chatgpt-detector-roberta"
    }
  ],
  "created_at": "2026-06-04T10:00:00Z",
  "finish_at": "2026-06-04T10:00:03Z"
}
```

The exact `is_real`, `confidence`, and timestamps depend on the loaded model and runtime.

- [ ] **Step 4: Add verification commands to README**

Append this section to `README.md`:

````markdown
## 手动验收

提交任务：

```bash
curl -X POST http://127.0.0.1:8000/detect/text/create ^
  -H "Content-Type: application/json" ^
  -d "{\"texts\":[\"这是一段足够长的中文测试文本，用于验证接口是否正常工作。\",\"This is a long enough English paragraph used to verify that the API works correctly.\"]}"
```

查询任务：

```bash
curl "http://127.0.0.1:8000/detect/text?id=<generated-task-id>"
```

列出任务：

```bash
curl http://127.0.0.1:8000/detect/text/list
```
````

- [ ] **Step 5: Commit README verification**

If git is initialized, run:

```bash
git add README.md
git commit -m "docs: 补充文本检测接口验收命令" -m "AI-Coding: true" -m "AI-Tool: TophantAI"
```

---

## Self-Review

- Spec coverage: The plan covers `POST /detect/text/create`, `GET /detect/text?id=...`, `GET /detect/text/list`, automatic language detection, model selection, task statuses, partial failure behavior, `index`, `is_real`, `confidence`, `detected_language`, and `model_used`.
- Placeholder scan: No task depends on unspecified files or unnamed functions; model IDs are fixed to the names in the interface document.
- Type consistency: `TaskStore`, `TextDetector`, `DetectorResult`, `detect_language`, and response field names are consistent across tests and implementation tasks.
