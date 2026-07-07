from app.config import Settings
import pytest


def test_settings_use_documented_defaults():
    settings = Settings.from_env({})

    assert settings.zh_model_name == "chatgpt-detector-roberta-chinese"
    assert settings.en_model_name == "chatgpt-detector-roberta"
    assert settings.model_cache_dir is None
    assert settings.device == "auto"
    assert settings.local_files_only is False
    assert settings.backend == "stub"
    assert settings.real_label == "LABEL_0"
    assert settings.min_text_chars == 20
    assert settings.max_text_chars == 5000


def test_settings_can_be_overridden_by_environment():
    settings = Settings.from_env(
        {
            "TEXT_DETECT_ZH_MODEL": "local/zh",
            "TEXT_DETECT_EN_MODEL": "local/en",
            "TEXT_DETECT_MODEL_CACHE_DIR": "D:/hf-cache",
            "TEXT_DETECT_DEVICE": "cpu",
            "TEXT_DETECT_LOCAL_FILES_ONLY": "true",
            "TEXT_DETECT_BACKEND": "model",
            "TEXT_DETECT_REAL_LABEL": "LABEL_1",
            "TEXT_DETECT_MIN_CHARS": "8",
            "TEXT_DETECT_MAX_CHARS": "1200",
        }
    )

    assert settings.zh_model_name == "local/zh"
    assert settings.en_model_name == "local/en"
    assert settings.model_cache_dir == "D:/hf-cache"
    assert settings.device == "cpu"
    assert settings.local_files_only is True
    assert settings.backend == "model"
    assert settings.real_label == "LABEL_1"
    assert settings.min_text_chars == 8
    assert settings.max_text_chars == 1200


def test_settings_reports_invalid_integer_environment_variable():
    with pytest.raises(ValueError, match="TEXT_DETECT_MIN_CHARS must be an integer"):
        Settings.from_env({"TEXT_DETECT_MIN_CHARS": "abc"})
