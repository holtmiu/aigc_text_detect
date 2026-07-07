from collections.abc import Mapping
import os

from pydantic import BaseModel


class Settings(BaseModel):
    zh_model_name: str = "chatgpt-detector-roberta-chinese"
    en_model_name: str = "chatgpt-detector-roberta"
    model_cache_dir: str | None = None
    device: str = "auto"
    local_files_only: bool = False
    backend: str = "stub"
    real_label: str = "LABEL_0"
    min_text_chars: int = 20
    max_text_chars: int = 5000

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        return cls(
            zh_model_name=source.get("TEXT_DETECT_ZH_MODEL", cls.model_fields["zh_model_name"].default),
            en_model_name=source.get("TEXT_DETECT_EN_MODEL", cls.model_fields["en_model_name"].default),
            model_cache_dir=source.get("TEXT_DETECT_MODEL_CACHE_DIR") or None,
            device=source.get("TEXT_DETECT_DEVICE", cls.model_fields["device"].default),
            local_files_only=_parse_bool(source.get("TEXT_DETECT_LOCAL_FILES_ONLY", "false")),
            backend=source.get("TEXT_DETECT_BACKEND", cls.model_fields["backend"].default).strip().lower(),
            real_label=source.get("TEXT_DETECT_REAL_LABEL", cls.model_fields["real_label"].default),
            min_text_chars=_parse_int(
                source,
                "TEXT_DETECT_MIN_CHARS",
                cls.model_fields["min_text_chars"].default,
            ),
            max_text_chars=_parse_int(
                source,
                "TEXT_DETECT_MAX_CHARS",
                cls.model_fields["max_text_chars"].default,
            ),
        )


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(source: Mapping[str, str], key: str, default: int) -> int:
    value = source.get(key, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc


settings = Settings.from_env()
