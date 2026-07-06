from app.config import Settings
from app.detector import (
    FakeTextDetector,
    ModelDetector,
    StubTextDetector,
    TextDetector,
    select_model_name,
)


def test_select_model_name_routes_zh_to_chinese_model():
    settings = Settings.from_env({})

    assert select_model_name("zh", settings) == "chatgpt-detector-roberta-chinese"


def test_select_model_name_routes_en_to_english_model():
    settings = Settings.from_env({})

    assert select_model_name("en", settings) == "chatgpt-detector-roberta"


def test_stub_detector_implements_detector_protocol_and_uses_model_selection():
    detector = StubTextDetector(Settings.from_env({}))

    assert isinstance(detector, TextDetector)
    result = detector.predict("这是一段足够长的中文检测文本。", "zh")

    assert result.is_real is True
    assert result.confidence == 0.5
    assert result.model_used == "chatgpt-detector-roberta-chinese"


def test_fake_detector_can_return_configured_results_for_tests():
    detector = FakeTextDetector(
        Settings.from_env({}),
        scripted_results=[
            {"is_real": False, "confidence": 0.87},
        ],
    )

    result = detector.predict("This is long enough for fake detection.", "en")

    assert result.is_real is False
    assert result.confidence == 0.87
    assert result.model_used == "chatgpt-detector-roberta"


def test_model_detector_skeleton_exposes_load_options_without_loading_model():
    settings = Settings.from_env(
        {
            "TEXT_DETECT_MODEL_CACHE_DIR": "D:/hf-cache",
            "TEXT_DETECT_LOCAL_FILES_ONLY": "true",
            "TEXT_DETECT_DEVICE": "cpu",
        }
    )
    detector = ModelDetector(settings)

    assert detector.load_options() == {
        "cache_dir": "D:/hf-cache",
        "local_files_only": True,
        "device": "cpu",
    }
