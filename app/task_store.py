from __future__ import annotations

from copy import deepcopy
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
        task = {
            "task_id": uuid4().hex,
            "texts": list(texts),
            "status": "pending",
            "results": None,
            "created_at": utc_now(),
        }
        with self._lock:
            self._tasks[task["task_id"]] = task
        return _public_task(task)

    def get(self, task_id: str) -> dict | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return _public_task(task) if task else None

    def list(self) -> list[dict]:
        with self._lock:
            return [_task_summary(task) for task in self._tasks.values()]

    def finish(self, task_id: str, results: list[dict]) -> bool:
        status = _aggregate_status(results)
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            task["status"] = status
            task["results"] = deepcopy(results)
            task["finish_at"] = utc_now()
            return True


def _aggregate_status(results: list[dict]) -> str:
    success_count = sum(1 for result in results if result["status"] == "success")
    failed_count = sum(1 for result in results if result["status"] == "failed")
    if success_count and failed_count:
        return "partial"
    if failed_count and not success_count:
        return "failed"
    return "completed"


def _public_task(task: dict) -> dict:
    public = deepcopy(task)
    public.pop("texts", None)
    return public


def _task_summary(task: dict) -> dict:
    summary = {
        "task_id": task["task_id"],
        "status": task["status"],
        "created_at": task["created_at"],
    }
    if "finish_at" in task:
        summary["finish_at"] = task["finish_at"]
    if "error" in task:
        summary["error"] = task["error"]
    return summary
