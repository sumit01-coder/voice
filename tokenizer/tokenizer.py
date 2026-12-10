"""Byte Pair Encoding (BPE) tokenizer implemented from scratch in Python."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from tokenizer.normalizer import EnglishNormalizer


class BPETokenizer:
    """English-only BPE tokenizer with special tokens and JSON serialization."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    EOW_TOKEN = "</w>"

    SPECIAL_TOKENS = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1,
        BOS_TOKEN: 2,
        EOS_TOKEN: 3,
    }

    def __init__(self, normalizer: EnglishNormalizer | None = None) -> None:
        self.normalizer = normalizer or EnglishNormalizer()
        self.token_to_id: dict[str, int] = dict(self.SPECIAL_TOKENS)
        self.id_to_token: dict[int, str] = {v: k for k, v in self.SPECIAL_TOKENS.items()}
        self.merges: list[tuple[str, str]] = []
        self._merge_ranks: dict[tuple[str, str], int] = {}

    @property
    def pad_id(self) -> int:
        return self.SPECIAL_TOKENS[self.PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.SPECIAL_TOKENS[self.UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.SPECIAL_TOKENS[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.SPECIAL_TOKENS[self.EOS_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def _add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        return self.token_to_id[token]

    @staticmethod
    def _get_pair_counts(word_freqs: dict[tuple[str, ...], int]) -> Counter[tuple[str, str]]:
        pairs: Counter[tuple[str, str]] = Counter()
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs

    @staticmethod
    def _merge_pair(
        pair: tuple[str, str], word_freqs: dict[tuple[str, ...], int]
    ) -> dict[tuple[str, ...], int]:
        merged_token = pair[0] + pair[1]
        new_word_freqs: dict[tuple[str, ...], int] = {}
        for word, freq in word_freqs.items():
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                    new_word.append(merged_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_freqs[tuple(new_word)] = freq
        return new_word_freqs

    def train(self, texts: Iterable[str], vocab_size: int) -> None:
        """Train BPE merges on an iterable of texts up to vocab_size."""
        if vocab_size < len(self.SPECIAL_TOKENS):
            raise ValueError(f"vocab_size must be at least {len(self.SPECIAL_TOKENS)}")

        self.token_to_id = dict(self.SPECIAL_TOKENS)
        self.id_to_token = {v: k for k, v in self.SPECIAL_TOKENS.items()}
        self.merges = []
        self._merge_ranks = {}

        word_freqs: Counter[tuple[str, ...]] = Counter()
        chars: set[str] = set()

        for text in texts:
            normalized = self.normalizer.normalize(text)
            if not normalized:
                continue
            for word in normalized.split():
                symbols = tuple(list(word) + [self.EOW_TOKEN])
                word_freqs[symbols] += 1
                chars.update(symbols)

        for ch in sorted(chars):
            if len(self.token_to_id) >= vocab_size:
                break
            self._add_token(ch)

        word_freqs_dict = dict(word_freqs)
        while len(self.token_to_id) < vocab_size:
            pairs = self._get_pair_counts(word_freqs_dict)
            if not pairs:
                break
            best_pair = max(pairs, key=lambda p: (pairs[p], p))
            self.merges.append(best_pair)
            self._merge_ranks[best_pair] = len(self.merges) - 1
            self._add_token(best_pair[0] + best_pair[1])
            word_freqs_dict = self._merge_pair(best_pair, word_freqs_dict)

    def _tokenize_word(self, word: str) -> list[str]:
        symbols = list(word) + [self.EOW_TOKEN]
        if len(symbols) <= 1 or not self._merge_ranks:
            return symbols

        while len(symbols) > 1:
            pairs = [
                (self._merge_ranks[(symbols[i], symbols[i + 1])], i, (symbols[i], symbols[i + 1]))
                for i in range(len(symbols) - 1)
                if (symbols[i], symbols[i + 1]) in self._merge_ranks
            ]
            if not pairs:
                break
            _, _, best_pair = min(pairs, key=lambda x: x[0])
            new_symbols: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                    new_symbols.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return symbols

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        max_length: int | None = None,
        pad: bool = False,
    ) -> list[int]:
        """Encode text into a list of token IDs."""
        normalized = self.normalizer.normalize(text)
        ids: list[int] = []

        if add_special_tokens:
            ids.append(self.bos_id)

        if normalized:
            for word in normalized.split():
                for token in self._tokenize_word(word):
                    ids.append(self.token_to_id.get(token, self.unk_id))

        if add_special_tokens:
            ids.append(self.eos_id)

        if max_length is not None:
            ids = ids[:max_length]
            if pad and len(ids) < max_length:
                ids.extend([self.pad_id] * (max_length - len(ids)))

        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of token IDs back into a string."""
        special_ids = set(self.SPECIAL_TOKENS.values())
        tokens: list[str] = []
        for idx in ids:
            if skip_special_tokens and idx in special_ids:
                continue
            tokens.append(self.id_to_token.get(idx, self.UNK_TOKEN))

        text = "".join(tokens).replace(self.EOW_TOKEN, " ").strip()
        return text

    def save(self, path: str | Path) -> Path:
        """Save vocabulary, merges, and normalizer config to vocabulary.json."""
        target = Path(path)
        if target.suffix != ".json":
            target.mkdir(parents=True, exist_ok=True)
            target = target / "vocabulary.json"
        else:
            target.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "special_tokens": self.SPECIAL_TOKENS,
            "token_to_id": self.token_to_id,
            "merges": [list(pair) for pair in self.merges],
            "normalizer": {"lowercase": self.normalizer.lowercase},
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        """Load a BPETokenizer from a vocabulary.json file or directory."""
        target = Path(path)
        if target.is_dir():
            target = target / "vocabulary.json"

        payload = json.loads(target.read_text(encoding="utf-8"))
        normalizer_cfg = payload.get("normalizer", {})
        tokenizer = cls(normalizer=EnglishNormalizer(lowercase=normalizer_cfg.get("lowercase", False)))
        raw_vocab = payload.get("token_to_id") or payload.get("vocab")
        tokenizer.token_to_id = {k: int(v) for k, v in raw_vocab.items()}
        tokenizer.id_to_token = {int(v): k for k, v in tokenizer.token_to_id.items()}
        tokenizer.merges = [tuple(pair) for pair in payload.get("merges", [])]
        tokenizer._merge_ranks = {pair: idx for idx, pair in enumerate(tokenizer.merges)}
        return tokenizer
