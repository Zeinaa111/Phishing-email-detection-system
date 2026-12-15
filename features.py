import re
import numpy as np
import pandas as pd

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
URGENCY_WORDS = {
    "urgent",
    "immediately",
    "verify",
    "suspended",
    "password",
    "account",
    "bank",
    "confirm",
    "expire",
    "expires",
    "action required",
    "click here",
    "security alert",
    "update your",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_indicators(text: str) -> dict:
    raw = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    cleaned = clean_text(raw)
    lower = cleaned.lower()

    char_len = len(cleaned)
    words = cleaned.split()
    word_count = len(words)
    url_count = len(URL_PATTERN.findall(raw))
    urgency_count = sum(1 for phrase in URGENCY_WORDS if phrase in lower)

    letters = [ch for ch in cleaned if ch.isalpha()]
    upper_count = sum(1 for ch in letters if ch.isupper())
    upper_ratio = (upper_count / len(letters)) if letters else 0.0
    exclam_count = cleaned.count("!")

    return {
        "char_len": char_len,
        "word_count": word_count,
        "url_count": url_count,
        "urgency_count": urgency_count,
        "upper_ratio": round(float(upper_ratio), 6),
        "exclam_count": exclam_count,
    }


def indicators_to_array(features: dict) -> np.ndarray:
    return np.array(
        [[
            float(features["char_len"]),
            float(features["word_count"]),
            float(features["url_count"]),
            float(features["urgency_count"]),
            float(features["upper_ratio"]),
            float(features["exclam_count"]),
        ]],
        dtype=float,
    )