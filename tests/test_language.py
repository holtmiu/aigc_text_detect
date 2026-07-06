from app.language import detect_language


def test_detect_language_returns_zh_when_text_contains_chinese():
    assert detect_language("这是一段用于检测的中文文本。") == "zh"


def test_detect_language_returns_en_when_text_has_no_chinese():
    assert detect_language("This is an English paragraph.") == "en"


def test_detect_language_returns_zh_for_mixed_text_with_chinese():
    assert detect_language("This mixed paragraph 包含中文 characters.") == "zh"
