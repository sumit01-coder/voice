"""Offline English spoken-form text normalizer for SVA-NLP and SVA-TTS."""

from __future__ import annotations

import re
import unicodedata

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

_ORDINAL_ONES = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
    15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth",
}
_ORDINAL_TENS = {
    20: "twentieth", 30: "thirtieth", 40: "fortieth", 50: "fiftieth",
    60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth",
}

_ABBREVIATIONS = (
    (re.compile(r"\bmr\.", re.IGNORECASE), "mister"),
    (re.compile(r"\bmrs\.", re.IGNORECASE), "missus"),
    (re.compile(r"\bms\.", re.IGNORECASE), "miss"),
    (re.compile(r"\bdr\.", re.IGNORECASE), "doctor"),
    (re.compile(r"\bprof\.", re.IGNORECASE), "professor"),
    (re.compile(r"\bst\.", re.IGNORECASE), "saint"),
    (re.compile(r"\bave\.", re.IGNORECASE), "avenue"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\betc\.", re.IGNORECASE), "et cetera"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\bno\.\s*(?=\d)", re.IGNORECASE), "number "),
)


def int_to_words(n: int) -> str:
    """Convert an integer (up to 999,999,999,999) into spoken English words."""
    if n < 0:
        return f"minus {int_to_words(-n)}"
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {int_to_words(r)}"
    for scale, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")):
        if n >= scale:
            q, r = divmod(n, scale)
            left = f"{int_to_words(q)} {name}"
            return left if r == 0 else f"{left} {int_to_words(r)}"
    return str(n)


def ordinal_to_words(n: int) -> str:
    """Convert a positive integer into its English ordinal word form."""
    if n <= 0:
        return int_to_words(n)
    if n in _ORDINAL_ONES:
        return _ORDINAL_ONES[n]
    if n in _ORDINAL_TENS:
        return _ORDINAL_TENS[n]
    if n < 100:
        t, r = divmod(n, 10)
        return f"{_TENS[t]} {_ORDINAL_ONES[r]}"
    words = int_to_words(n).split()
    last = words[-1]
    if last in ("one", "two", "three", "five", "eight", "nine", "twelve"):
        mapping = {
            "one": "first", "two": "second", "three": "third", "five": "fifth",
            "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
        }
        words[-1] = mapping[last]
    elif last.endswith("y"):
        words[-1] = f"{last[:-1]}ieth"
    else:
        words[-1] = f"{last}th"
    return " ".join(words)


def _expand_decimal(num_str: str) -> str:
    if "." not in num_str:
        return int_to_words(int(num_str))
    whole, frac = num_str.split(".", 1)
    whole_words = int_to_words(int(whole)) if whole else "zero"
    frac_words = " ".join(_ONES[int(d)] for d in frac if d.isdigit())
    return f"{whole_words} point {frac_words}".strip()


def _replace_currency(m: re.Match) -> str:
    raw = m.group(1).replace(",", "")
    if "." in raw:
        dollars_s, cents_s = raw.split(".", 1)
        dollars = int(dollars_s) if dollars_s else 0
        cents = int((cents_s + "00")[:2])
        d_unit = "dollar" if dollars == 1 else "dollars"
        if cents == 0:
            return f"{int_to_words(dollars)} {d_unit}"
        c_unit = "cent" if cents == 1 else "cents"
        return f"{int_to_words(dollars)} {d_unit} and {int_to_words(cents)} {c_unit}"
    dollars = int(raw)
    d_unit = "dollar" if dollars == 1 else "dollars"
    return f"{int_to_words(dollars)} {d_unit}"


def _replace_time(m: re.Match) -> str:
    hour = int(m.group(1))
    minute = int(m.group(2))
    ampm = (m.group(3) or "").strip().lower().replace(".", "")
    h_words = int_to_words(hour)
    if minute == 0:
        m_words = "o'clock" if not ampm else ""
    elif minute < 10:
        m_words = f"oh {int_to_words(minute)}"
    else:
        m_words = int_to_words(minute)
    suffix = " a m" if ampm == "am" else (" p m" if ampm == "pm" else "")
    return f"{h_words} {m_words}{suffix}".strip()


def normalize_for_speech(text: str) -> str:
    """Normalize English text into clean spoken form suitable for NLP and SVA-TTS."""
    out = unicodedata.normalize("NFC", text or "")
    out = out.replace("—", ", ").replace("–", ", ").replace(";", ",")
    out = out.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")

    for pattern, repl in _ABBREVIATIONS:
        out = pattern.sub(repl, out)

    out = re.sub(r"\$(\d[\d,]*(?:\.\d+)?)", _replace_currency, out)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: f"{_expand_decimal(m.group(1))} percent", out)
    out = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s*(a\.?m\.?|p\.?m\.?))?\b", _replace_time, out, flags=re.IGNORECASE)
    out = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: ordinal_to_words(int(m.group(1))), out, flags=re.IGNORECASE)
    out = re.sub(r"\b(\d[\d,]*\.\d+)\b", lambda m: _expand_decimal(m.group(1).replace(",", "")), out)
    out = re.sub(r"\b(\d[\d,]*)\b", lambda m: int_to_words(int(m.group(1).replace(",", ""))), out)

    out = out.replace("&", " and ").replace("+", " plus ").replace("=", " equals ").replace("@", " at ")
    out = re.sub(r"[^\w\s.,!?'\-]", " ", out)
    out = re.sub(r"\s+([.,!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out
