from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.detector import FakeTextDetector, StubTextDetector
from app.main import create_app


def build_client(settings: Settings | None = None) -> TestClient:
    runtime_settings = settings or Settings.from_env({})
    app = create_app(
        settings=runtime_settings,
        detector=FakeTextDetector(runtime_settings),
    )
    return TestClient(app)


class RaisingDetector:
    def predict(self, text: str, language: str):
        raise RuntimeError("model unavailable")


def test_create_text_task_returns_task_id():
    client = build_client()

    response = client.post("/detect/text/create", json={"texts": ["这是一段足够长的中文检测文本，用于验证接口创建任务。"]})

    assert response.status_code == 200
    assert "task_id" in response.json()


def test_create_text_task_rejects_missing_texts():
    client = build_client()

    response = client.post("/detect/text/create", json={})

    assert response.status_code == 400
    assert response.json() == {"error": "texts is required"}


def test_query_unknown_task_returns_404():
    client = build_client()

    response = client.get("/detect/text?id=missing")

    assert response.status_code == 404
    assert response.json() == {"error": "task not found"}


def test_query_completed_text_task_returns_results_and_no_raw_texts():
    client = build_client()
    created = client.post(
        "/detect/text/create",
        json={
            "texts": [
                "这是一段足够长的中文检测文本，用于验证中文模型选择。",
                "This is a long enough English paragraph for API testing.",
            ]
        },
    ).json()

    response = client.get(f"/detect/text?id={created['task_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["task_id"] == created["task_id"]
    assert body["status"] == "completed"
    assert body["results"][0]["index"] == 0
    assert body["results"][0]["status"] == "success"
    assert body["results"][0]["detected_language"] == "zh"
    assert body["results"][0]["model_used"] == "chatgpt-detector-roberta-chinese"
    assert body["results"][1]["detected_language"] == "en"
    assert body["results"][1]["model_used"] == "chatgpt-detector-roberta"
    assert "texts" not in body
    assert "这是一段足够长" not in response.text


def test_short_and_long_texts_fail_at_item_level():
    settings = Settings.from_env({"TEXT_DETECT_MIN_CHARS": "5", "TEXT_DETECT_MAX_CHARS": "10"})
    client = build_client(settings)
    created = client.post(
        "/detect/text/create",
        json={"texts": ["too short", "this text is too long"]},
    ).json()

    response = client.get(f"/detect/text?id={created['task_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial"
    assert body["results"][0]["status"] == "success"
    assert body["results"][1] == {"index": 1, "status": "failed", "error": "text too long"}


def test_all_invalid_items_mark_task_failed():
    settings = Settings.from_env({"TEXT_DETECT_MIN_CHARS": "20"})
    client = build_client(settings)
    created = client.post("/detect/text/create", json={"texts": ["short"]}).json()

    response = client.get(f"/detect/text?id={created['task_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["results"] == [{"index": 0, "status": "failed", "error": "text too short"}]


def test_detector_exception_marks_task_failed_instead_of_leaking_500():
    runtime_settings = Settings.from_env({"TEXT_DETECT_MIN_CHARS": "5"})
    app = create_app(settings=runtime_settings, detector=RaisingDetector())
    client = TestClient(app)

    response = client.post("/detect/text/create", json={"texts": ["long enough text"]})

    assert response.status_code == 200
    task_id = response.json()["task_id"]
    task = client.get(f"/detect/text?id={task_id}").json()
    assert task["status"] == "failed"
    assert task["results"] == [{"index": 0, "status": "failed", "error": "model unavailable"}]


def test_create_app_selects_detector_from_backend_setting(monkeypatch):
    created_settings = []

    class NoLoadModelDetector:
        def __init__(self, runtime_settings):
            created_settings.append(runtime_settings)

        def predict(self, text: str, language: str):
            raise AssertionError("not used")

    monkeypatch.setattr("app.main.ModelDetector", NoLoadModelDetector)

    stub_app = create_app(settings=Settings.from_env({"TEXT_DETECT_BACKEND": "stub"}))
    model_settings = Settings.from_env({"TEXT_DETECT_BACKEND": "model"})
    model_app = create_app(settings=model_settings)

    assert isinstance(stub_app.state.detector, StubTextDetector)
    assert isinstance(model_app.state.detector, NoLoadModelDetector)
    assert created_settings == [model_settings]


def test_create_app_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unsupported TEXT_DETECT_BACKEND"):
        create_app(settings=Settings.from_env({"TEXT_DETECT_BACKEND": "unknown"}))


def test_list_text_tasks_returns_task_summaries_without_raw_texts():
    client = build_client()
    client.post("/detect/text/create", json={"texts": ["这是一段足够长的中文检测文本，用于验证任务列表。"]})

    response = client.get("/detect/text/list")

    assert response.status_code == 200
    body = response.json()
    assert body[0]["status"] == "completed"
    assert "created_at" in body[0]
    assert "texts" not in body[0]
    assert "results" not in body[0]
