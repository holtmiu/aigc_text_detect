from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import Settings, settings as default_settings
from app.detector import ModelDetector, StubTextDetector, TextDetector
from app.language import detect_language
from app.task_store import TaskStore


def create_app(
    settings: Settings | None = None,
    detector: TextDetector | None = None,
    store: TaskStore | None = None,
) -> FastAPI:
    runtime_settings = settings or default_settings
    app = FastAPI(title="AIGC Text Detection API")
    app.state.settings = runtime_settings
    app.state.detector = detector or _create_detector(runtime_settings)
    app.state.store = store or TaskStore()

    @app.post("/detect/text/create")
    def create_text_task(request: Request, payload: dict[str, Any]):
        texts_error = _validate_texts_payload(payload)
        if texts_error:
            return JSONResponse(status_code=400, content={"error": texts_error})

        texts = [text.strip() for text in payload["texts"]]
        task = request.app.state.store.create(texts)
        _process_text_task(
            request.app.state.store,
            request.app.state.detector,
            request.app.state.settings,
            task["task_id"],
            texts,
        )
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


def _create_detector(runtime_settings: Settings) -> TextDetector:
    if runtime_settings.backend == "stub":
        return StubTextDetector(runtime_settings)
    if runtime_settings.backend == "model":
        return ModelDetector(runtime_settings)
    raise ValueError(f"Unsupported TEXT_DETECT_BACKEND: {runtime_settings.backend}")


def _validate_texts_payload(payload: dict[str, Any]) -> str | None:
    if "texts" not in payload:
        return "texts is required"
    texts = payload["texts"]
    if not isinstance(texts, list) or not texts:
        return "texts is required"
    if not all(isinstance(text, str) for text in texts):
        return "texts is required"
    if any(text.strip() == "" for text in texts):
        return "text is empty"
    return None


def _process_text_task(
    store: TaskStore,
    detector: TextDetector,
    runtime_settings: Settings,
    task_id: str,
    texts: list[str],
) -> None:
    results: list[dict] = []
    for index, text in enumerate(texts):
        if len(text) < runtime_settings.min_text_chars:
            results.append({"index": index, "status": "failed", "error": "text too short"})
            continue
        if len(text) > runtime_settings.max_text_chars:
            results.append({"index": index, "status": "failed", "error": "text too long"})
            continue

        language = detect_language(text)
        try:
            prediction = detector.predict(text, language)
        except Exception as exc:
            results.append({"index": index, "status": "failed", "error": str(exc)})
            continue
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
