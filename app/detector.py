from dataclasses import dataclass
from pathlib import PurePath
from typing import Any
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
        return display_model_name(runtime_settings.zh_model_name)
    return display_model_name(runtime_settings.en_model_name)


def display_model_name(model_name_or_path: str) -> str:
    normalized = model_name_or_path.rstrip("/\\")
    return PurePath(normalized).name or normalized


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


@dataclass(frozen=True)
class LoadedSequenceClassifier:
    tokenizer: Any
    model: Any
    model_name: str
    load_options: dict[str, Any]
    device: str | None
    torch: Any


class HuggingFaceSequenceClassifierLoader:
    def __init__(
        self,
        tokenizer_cls: Any | None = None,
        model_cls: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self._tokenizer_cls = tokenizer_cls
        self._model_cls = model_cls
        self._torch = torch_module

    def load(
        self,
        model_name: str,
        load_options: dict[str, Any],
        device: str,
    ) -> LoadedSequenceClassifier:
        tokenizer_cls, model_cls, torch_module = self._resolve_dependencies()
        tokenizer = tokenizer_cls.from_pretrained(model_name, **load_options)
        model = model_cls.from_pretrained(model_name, **load_options)
        resolved_device = _resolve_device(device, torch_module)
        if resolved_device:
            model = model.to(resolved_device)
        model.eval()
        return LoadedSequenceClassifier(
            tokenizer=tokenizer,
            model=model,
            model_name=model_name,
            load_options=load_options,
            device=resolved_device,
            torch=torch_module,
        )

    def _resolve_dependencies(self) -> tuple[Any, Any, Any]:
        if self._tokenizer_cls is not None and self._model_cls is not None and self._torch is not None:
            return self._tokenizer_cls, self._model_cls, self._torch

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Real model backend requires torch and transformers. "
                "Install deployment dependencies before using TEXT_DETECT_BACKEND=model."
            ) from exc

        return (
            self._tokenizer_cls or AutoTokenizer,
            self._model_cls or AutoModelForSequenceClassification,
            self._torch or torch,
        )


class ModelDetector:
    def __init__(
        self,
        runtime_settings: Settings = settings,
        loader: HuggingFaceSequenceClassifierLoader | None = None,
    ) -> None:
        self._settings = runtime_settings
        self._loader = loader or HuggingFaceSequenceClassifierLoader()
        self._models = {
            "zh": self._loader.load(
                self._settings.zh_model_name,
                self._model_load_options(),
                self._settings.device,
            ),
            "en": self._loader.load(
                self._settings.en_model_name,
                self._model_load_options(),
                self._settings.device,
            ),
        }

    def load_options(self) -> dict:
        options = self._model_load_options()
        options["device"] = self._settings.device
        return options

    def _model_load_options(self) -> dict[str, Any]:
        options = {
            "local_files_only": self._settings.local_files_only,
        }
        if self._settings.model_cache_dir:
            options["cache_dir"] = self._settings.model_cache_dir
        return options

    def predict(self, text: str, language: Language) -> DetectorResult:
        loaded = self._models[language]
        encoded = loaded.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        model_device = getattr(loaded.model, "device", None)
        if model_device is not None:
            encoded = {key: value.to(model_device) for key, value in encoded.items()}

        with loaded.torch.no_grad():
            outputs = loaded.model(**encoded)
            probabilities = loaded.torch.softmax(outputs.logits[0], dim=-1)

        label_index = _tensor_argmax(probabilities)
        confidence = _tensor_probability(probabilities, label_index)
        label = _label_for_index(loaded.model, label_index)
        return DetectorResult(
            is_real=label == self._settings.real_label,
            confidence=confidence,
            model_used=display_model_name(loaded.model_name),
        )


def _label_for_index(model: Any, label_index: int) -> str:
    id2label = getattr(getattr(model, "config", None), "id2label", None) or {}
    return str(id2label.get(label_index, f"LABEL_{label_index}"))


def _tensor_argmax(tensor: Any) -> int:
    value = tensor.argmax()
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _tensor_probability(tensor: Any, index: int) -> float:
    values = getattr(tensor, "values", None)
    if isinstance(values, (list, tuple)):
        return float(values[index])
    return float(tensor[index].item())


def _resolve_device(device: str, torch_module: Any) -> str | None:
    if device == "auto":
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None and cuda.is_available():
            return "cuda"
        return "cpu"
    return device or None
