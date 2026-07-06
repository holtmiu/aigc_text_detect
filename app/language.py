import re
from typing import Literal


Language = Literal["zh", "en"]

_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def detect_language(text: str) -> Language:
    if _CHINESE_RE.search(text):
        return "zh"
    return "en"
