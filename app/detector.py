from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from app.config import Settings, settings
from app.language import Language


@dataclass(frozen=True)
class DetectorResult:
    is_real: bool
    confidence: float
    model_used: str


@runtime_checkable
class TextDetector(Protocol):
    def predict(self, text: str, language: Language) -> DetectorResult:
        ...


def select_model_name(language: Language, runtime_settings: Settings) -> str:
    if language == "zh":
        return runtime_settings.zh_model_name
    return runtime_settings.en_model_name


class StubTextDetector:
    def __init__(self, runtime_settings: Settings = settings) -> None:
        self._settings = runtime_settings

    def predict(self, text: str, language: Language) -> DetectorResult:
        return DetectorResult(
            is_real=True,
            confidence=0.5,
            model_used=select_model_name(language, self._settings),
        )


class FakeTextDetector:
    def __init__(
        self,
        runtime_settings: Settings = settings,
        scripted_results: list[dict] | None = None,
    ) -> None:
        self._settings = runtime_settings
        self._scripted_results = list(scripted_results or [])

    def predict(self, text: str, language: Language) -> DetectorResult:
        result = self._scripted_results.pop(0) if self._scripted_results else {"is_real": True, "confidence": 0.5}
        return DetectorResult(
            is_real=bool(result["is_real"]),
            confidence=float(result["confidence"]),
            model_used=select_model_name(language, self._settings),
        )


class ModelDetector:
    """Skeleton for a future real model-backed detector.

    This class intentionally does not import or load model libraries. Server
    deployment can replace `predict` with a HuggingFace-backed implementation
    without changing route or task-store code.
    """

    def __init__(self, runtime_settings: Settings = settings) -> None:
        self._settings = runtime_settings

    def load_options(self) -> dict:
        options = {
            "local_files_only": self._settings.local_files_only,
            "device": self._settings.device,
        }
        if self._settings.model_cache_dir:
            options["cache_dir"] = self._settings.model_cache_dir
        return options

    def predict(self, text: str, language: Language) -> DetectorResult:
        raise NotImplementedError("Real model inference is not implemented in this stub build.")
