# AIGC Text Detection Development Goal And Phases

## Goal

Build an initial AIGC text detection backend that follows the confirmed API document and is ready for iterative production hardening.

The first development target is a working FastAPI service that:

- Exposes `POST /detect/text/create`, `GET /detect/text?id={task_id}`, and `GET /detect/text/list`.
- Accepts `texts: array[string]` directly in the request body.
- Automatically detects whether each text is Chinese or non-Chinese.
- Selects `chatgpt-detector-roberta-chinese` for Chinese text.
- Selects `chatgpt-detector-roberta` for non-Chinese text.
- Returns task-level `pending`, `completed`, `partial`, and `failed` states consistent with the existing image/audio/video API style.
- Keeps model names, model cache path, device selection, and offline/online loading behavior configurable through environment variables.
- Uses TDD for every behavior change: write failing tests first, verify failure, implement minimal code, verify passing tests.
- Uses Subagent-Driven Development: one focused implementation subagent per phase/task, followed by spec compliance review and code quality review.

## Non-Goals For Initial Development

- No frontend.
- No database persistence unless explicitly added in a later phase.
- No distributed queue in the first implementation.
- No file upload or URL-based text document detection.
- No support for PDF/DOCX parsing.
- No manual hardcoded local model paths in source code.

## Current Inputs

- Interface document: `AIGC文本检测接口文档.md`
- Detailed implementation task plan: `docs/superpowers/plans/2026-07-06-aigc-text-detection.md`
- Existing reference document: `斗象-接口文档.pdf`

## Required Execution Method

Development will use Subagent-Driven TDD.

For each phase:

1. The controller extracts the exact phase requirements and sends them to a fresh implementation subagent.
2. The implementation subagent must follow TDD:
   - Add or update tests first.
   - Run the focused test command and verify the expected failure.
   - Implement the minimum production code.
   - Run the focused test command and verify passing.
   - Run the relevant wider test suite.
   - Report changed files, commands run, and any concerns.
3. The controller dispatches a spec compliance reviewer.
4. If the spec reviewer finds gaps, the implementer fixes them and the reviewer rechecks.
5. The controller dispatches a code quality reviewer.
6. If the quality reviewer finds issues, the implementer fixes them and the reviewer rechecks.
7. Only after both reviews pass can the phase be marked complete.

## Environment Variable Model Loading Requirements

All model and static-resource loading must go through configuration. Source code must not hardcode local filesystem paths.

Required environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `TEXT_DETECT_ZH_MODEL` | `chatgpt-detector-roberta-chinese` | Chinese text detector model identifier or local model directory |
| `TEXT_DETECT_EN_MODEL` | `chatgpt-detector-roberta` | Non-Chinese/English detector model identifier or local model directory |
| `TEXT_DETECT_MODEL_CACHE_DIR` | empty | Optional Hugging Face cache directory for model/tokenizer files |
| `TEXT_DETECT_DEVICE` | `auto` | Inference device: `auto`, `cpu`, `cuda`, or device index string |
| `TEXT_DETECT_LOCAL_FILES_ONLY` | `false` | When `true`, load models only from local cache/local paths |
| `TEXT_DETECT_MIN_CHARS` | `20` | Minimum accepted text length after trimming |
| `TEXT_DETECT_MAX_CHARS` | `5000` | Maximum accepted text length after trimming |

Configuration rules:

- `app/config.py` owns all environment parsing and defaults.
- `app/detector.py` receives normalized settings and never reads environment variables directly.
- The Hugging Face loader passes `cache_dir` and `local_files_only` to both tokenizer and model loading.
- Tests use fake detector objects and do not require model downloads.
- At least one test must verify environment variables override model names and cache behavior.

## Phase Plan

### Phase 0: Project Bootstrap

Purpose: Create the minimal backend project structure and test runner.

Expected deliverables:

- `requirements.txt`
- `app/__init__.py`
- `README.md`
- Baseline pytest command documented

Quality standard:

- Dependencies are explicit and pinned enough for reproducible initial development.
- No production behavior is implemented in this phase beyond package structure.
- No model download is triggered.

### Phase 1: API Schemas And Validation

Purpose: Implement request and response contracts from the interface document.

Expected deliverables:

- `app/schemas.py`
- `app/config.py`
- Schema validation tests

Quality standard:

- `texts` is required.
- `texts` must be a non-empty list.
- Blank text items are rejected or converted into item-level failures according to the API behavior chosen in implementation.
- Response field names match the document exactly: `task_id`, `status`, `results`, `error`, `created_at`, `finish_at`, `index`, `is_real`, `confidence`, `detected_language`, `model_used`.
- Tests are written before schema implementation.

### Phase 2: Environment-Based Configuration

Purpose: Normalize all model/static-resource settings behind environment variables.

Expected deliverables:

- Config object that reads all required `TEXT_DETECT_*` variables.
- Tests proving defaults and environment overrides.
- Clear README section listing environment variables.

Quality standard:

- No hardcoded local filesystem path exists in detector code.
- Model identifiers can be remote Hugging Face IDs or local directories.
- Cache directory and offline loading are configurable.
- Tests do not access the network.

### Phase 3: Language Detection And Model Routing

Purpose: Route each text item to the correct model based on automatic language detection.

Expected deliverables:

- `app/language.py`
- Model selection helper in `app/detector.py`
- Unit tests for Chinese, English, and mixed text.

Quality standard:

- Any text containing CJK unified ideographs is treated as `zh`.
- Text without Chinese characters is treated as `en`.
- Mixed Chinese/English text routes to the Chinese model.
- Tests are deterministic and network-free.

### Phase 4: Task Lifecycle

Purpose: Implement task creation, result storage, status aggregation, and list/query behavior.

Expected deliverables:

- `app/task_store.py`
- Unit tests for `pending`, `completed`, `partial`, and `failed`.

Quality standard:

- Internal task storage must not expose raw submitted text in public responses.
- `partial` is returned when at least one item succeeds and at least one item fails.
- `failed` is returned when all items fail or when a task-level parameter error occurs.
- Timestamps are UTC ISO strings ending in `Z`.

### Phase 5: Detector Abstraction And Hugging Face Loader

Purpose: Add a production detector interface and a fake detector for tests.

Expected deliverables:

- `TextDetector` protocol/interface.
- `FakeTextDetector` for tests.
- `HuggingFaceTextDetector` for runtime.
- Tests for model selection and loader parameter construction.

Quality standard:

- Unit/API tests use fake detector by dependency injection.
- Runtime detector uses environment-derived settings.
- `cache_dir`, `local_files_only`, and device are passed through consistently.
- Model/tokenizer loading is cached and not repeated per request.
- No test requires `chatgpt-detector-roberta*` models to be downloaded.

### Phase 6: FastAPI Routes

Purpose: Implement the three documented API endpoints.

Expected deliverables:

- `app/main.py`
- API tests for create/query/list/error cases.

Quality standard:

- `POST /detect/text/create` returns `{ "task_id": "..." }`.
- Missing `texts` returns HTTP 400 with `{ "error": "texts is required" }`.
- Unknown task query returns HTTP 404 with `{ "error": "task not found" }`.
- Successful results include `index`, `status`, `is_real`, `confidence`, `detected_language`, and `model_used`.
- Raw text is not returned in responses.

### Phase 7: Local Verification And Documentation

Purpose: Make the service easy to run and verify locally.

Expected deliverables:

- README setup commands.
- README environment variable table.
- README curl examples.
- Full test run result.

Quality standard:

- `pytest -q` passes.
- Service starts with `uvicorn app.main:app`.
- Curl examples match the interface document.
- Documentation states that first runtime model load may download resources unless `TEXT_DETECT_LOCAL_FILES_ONLY=true`.

## Review Checkpoints

After each phase, the controller must record:

- Changed files.
- Tests added.
- Commands run and results.
- Spec compliance review result.
- Code quality review result.
- Open concerns or explicit statement that there are none.

## Approval Gate

Implementation should not start until this development goal and phase plan is approved.

After approval, each phase will receive a separate phase contract with:

- Scope.
- Deliverables.
- Test cases.
- Acceptance criteria.
- Reviewer checklist.

