from app.task_store import TaskStore


def test_create_task_starts_pending_without_exposing_texts():
    store = TaskStore()

    task = store.create(["sensitive submitted text"])

    assert task["status"] == "pending"
    assert task["results"] is None
    assert task["created_at"].endswith("Z")
    assert "texts" not in task


def test_finish_task_marks_completed_when_all_items_succeed():
    store = TaskStore()
    task = store.create(["This is long enough for testing."])

    store.finish(
        task["task_id"],
        [
            {
                "index": 0,
                "status": "success",
                "is_real": True,
                "confidence": 0.5,
                "detected_language": "en",
                "model_used": "chatgpt-detector-roberta",
            }
        ],
    )

    saved = store.get(task["task_id"])
    assert saved["status"] == "completed"
    assert saved["finish_at"].endswith("Z")
    assert "texts" not in saved


def test_finish_task_marks_partial_when_success_and_failure_mix():
    store = TaskStore()
    task = store.create(["valid text", "short"])

    store.finish(
        task["task_id"],
        [
            {
                "index": 0,
                "status": "success",
                "is_real": True,
                "confidence": 0.5,
                "detected_language": "en",
                "model_used": "chatgpt-detector-roberta",
            },
            {"index": 1, "status": "failed", "error": "text too short"},
        ],
    )

    assert store.get(task["task_id"])["status"] == "partial"


def test_finish_task_marks_failed_when_all_items_fail():
    store = TaskStore()
    task = store.create(["short"])

    store.finish(task["task_id"], [{"index": 0, "status": "failed", "error": "text too short"}])

    assert store.get(task["task_id"])["status"] == "failed"


def test_finish_unknown_task_id_returns_false():
    store = TaskStore()

    result = store.finish("missing", [{"index": 0, "status": "failed", "error": "model error"}])

    assert result is False


def test_task_store_annotations_are_safe_when_class_has_list_method():
    assert TaskStore.finish.__annotations__["results"] == "list[dict]"


def test_list_tasks_omits_results_and_texts():
    store = TaskStore()
    store.create(["sensitive submitted text"])

    listed = store.list()

    assert listed[0]["status"] == "pending"
    assert "texts" not in listed[0]
    assert "results" not in listed[0]
