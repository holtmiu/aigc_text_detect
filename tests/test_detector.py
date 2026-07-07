from app.config import Settings
from app.detector import (
    DetectorResult,
    FakeTextDetector,
    HuggingFaceSequenceClassifierLoader,
    ModelDetector,
    StubTextDetector,
    TextDetector,
    select_model_name,
)


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def to(self, device):
        return self

    def argmax(self):
        return max(range(len(self.values)), key=self.values.__getitem__)

    def item(self):
        return self.values


class FakeTorch:
    class no_grad:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, traceback):
            return False

    @staticmethod
    def softmax(logits, dim):
        return FakeTensor([0.2, 0.8])


class FakeTokenizer:
    @classmethod
    def from_pretrained(cls, model_name, **load_options):
        return cls(model_name, load_options)

    def __init__(self, model_name, load_options):
        self.model_name = model_name
        self.load_options = load_options

    def __call__(self, text, **kwargs):
        return {"input_ids": FakeTensor([1, 2, 3])}


class FakeModelOutput:
    logits = [FakeTensor([0.1, 0.9])]


class FakeModel:
    @classmethod
    def from_pretrained(cls, model_name, **load_options):
        return cls(model_name, load_options)

    def __init__(self, model_name, load_options):
        self.model_name = model_name
        self.load_options = load_options
        self.config = type("Config", (), {"id2label": {0: "LABEL_0", 1: "LABEL_1"}})()
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, **inputs):
        return FakeModelOutput()


def test_select_model_name_routes_zh_to_chinese_model():
    settings = Settings.from_env({})

    assert select_model_name("zh", settings) == "chatgpt-detector-roberta-chinese"


def test_select_model_name_routes_en_to_english_model():
    settings = Settings.from_env({})

    assert select_model_name("en", settings) == "chatgpt-detector-roberta"


def test_select_model_name_returns_basename_for_local_model_path():
    settings = Settings.from_env(
        {
            "TEXT_DETECT_ZH_MODEL": "/data/huggingface_models/chatgpt-detector-roberta-chinese",
            "TEXT_DETECT_EN_MODEL": "/data/huggingface_models/chatgpt-detector-roberta",
        }
    )

    assert select_model_name("zh", settings) == "chatgpt-detector-roberta-chinese"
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
    detector = ModelDetector(
        settings,
        loader=HuggingFaceSequenceClassifierLoader(
            tokenizer_cls=FakeTokenizer,
            model_cls=FakeModel,
            torch_module=FakeTorch,
        ),
    )

    assert detector.load_options() == {
        "cache_dir": "D:/hf-cache",
        "local_files_only": True,
        "device": "cpu",
    }


def test_huggingface_loader_uses_environment_model_paths_and_load_options():
    settings = Settings.from_env(
        {
            "TEXT_DETECT_ZH_MODEL": "D:/models/zh",
            "TEXT_DETECT_EN_MODEL": "D:/models/en",
            "TEXT_DETECT_MODEL_CACHE_DIR": "D:/hf-cache",
            "TEXT_DETECT_LOCAL_FILES_ONLY": "true",
            "TEXT_DETECT_DEVICE": "cpu",
        }
    )

    loader = HuggingFaceSequenceClassifierLoader(
        tokenizer_cls=FakeTokenizer,
        model_cls=FakeModel,
        torch_module=FakeTorch,
    )
    detector = ModelDetector(settings, loader=loader)

    assert detector._models["zh"].model_name == "D:/models/zh"
    assert detector._models["en"].model_name == "D:/models/en"
    assert detector._models["zh"].load_options == {
        "cache_dir": "D:/hf-cache",
        "local_files_only": True,
    }
    assert detector._models["zh"].device == "cpu"


def test_model_detector_maps_configured_real_label_to_detector_result():
    settings = Settings.from_env(
        {
            "TEXT_DETECT_EN_MODEL": "D:/models/en",
            "TEXT_DETECT_DEVICE": "cpu",
            "TEXT_DETECT_REAL_LABEL": "LABEL_1",
        }
    )
    loader = HuggingFaceSequenceClassifierLoader(
        tokenizer_cls=FakeTokenizer,
        model_cls=FakeModel,
        torch_module=FakeTorch,
    )
    detector = ModelDetector(settings, loader=loader)

    result = detector.predict("This is long enough for model detection.", "en")

    assert result == DetectorResult(
        is_real=True,
        confidence=0.8,
        model_used="en",
    )
