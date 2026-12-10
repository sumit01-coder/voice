"""English text normalizer for SVA-Tokenizer."""

import re
import unicodedata


class EnglishNormalizer:
    """Normalizes English text with Unicode NFC, whitespace cleanup, and optional lowercasing."""

    def __init__(self, lowercase: bool = False) -> None:
        self.lowercase = lowercase

    def normalize(self, text: str) -> str:
        """Normalize a single string."""
        if not text:
            return ""
        text = unicodedata.normalize("NFC", text)
        if self.lowercase:
            text = text.lower()
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def __call__(self, text: str) -> str:
        return self.normalize(text)
