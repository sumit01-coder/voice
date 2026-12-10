"""From-scratch deterministic English Grapheme-to-Phoneme (G2P) converter for SVA."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import torch

from nlp.text_normalizer import normalize_for_speech

# ARPAbet phone set + structural/punctuation tokens (zero external dependencies)
PHONEME_VOCAB: List[str] = [
    "<pad>", "<unk>", "<eos>", " ",
    ".", ",", "!", "?", "-",
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY",
    "P", "R", "S", "SH", "T", "TH",
    "UH", "UW", "V", "W", "Y", "Z", "ZH",
]

# High-frequency irregular English words & SVA vocabulary
_LEXICON: Dict[str, List[str]] = {
    "a": ["AH"], "an": ["AE", "N"], "the": ["DH", "AH"],
    "i": ["AY"], "i'm": ["AY", "M"], "i've": ["AY", "V"], "i'll": ["AY", "L"],
    "you": ["Y", "UW"], "you're": ["Y", "UH", "R"], "your": ["Y", "AO", "R"],
    "he": ["HH", "IY"], "she": ["SH", "IY"], "we": ["W", "IY"], "they": ["DH", "EY"],
    "it": ["IH", "T"], "it's": ["IH", "T", "S"], "is": ["IH", "Z"], "are": ["AA", "R"],
    "was": ["W", "AA", "Z"], "were": ["W", "ER"], "be": ["B", "IY"], "been": ["B", "IH", "N"],
    "have": ["HH", "AE", "V"], "has": ["HH", "AE", "Z"], "do": ["D", "UW"], "does": ["D", "AH", "Z"],
    "hello": ["HH", "AH", "L", "OW"], "hi": ["HH", "AY"], "hey": ["HH", "EY"],
    "how": ["HH", "AW"], "what": ["W", "AH", "T"], "who": ["HH", "UW"],
    "where": ["W", "EH", "R"], "when": ["W", "EH", "N"], "why": ["W", "AY"],
    "today": ["T", "AH", "D", "EY"], "good": ["G", "UH", "D"], "morning": ["M", "AO", "R", "N", "IH", "NG"],
    "afternoon": ["AE", "F", "T", "ER", "N", "UW", "N"], "evening": ["IY", "V", "N", "IH", "NG"],
    "night": ["N", "AY", "T"], "name": ["N", "EY", "M"], "my": ["M", "AY"],
    "voice": ["V", "OY", "S"], "assistant": ["AH", "S", "IH", "S", "T", "AH", "N", "T"],
    "sva": ["EH", "S", "V", "IY", "EY"], "please": ["P", "L", "IY", "Z"],
    "thank": ["TH", "AE", "NG", "K"], "thanks": ["TH", "AE", "NG", "K", "S"],
    "yes": ["Y", "EH", "S"], "no": ["N", "OW"], "okay": ["OW", "K", "EY"],
    "sure": ["SH", "UH", "R"], "one": ["W", "AH", "N"], "two": ["T", "UW"],
    "three": ["TH", "R", "IY"], "four": ["F", "AO", "R"], "five": ["F", "AY", "V"],
    "six": ["S", "IH", "K", "S"], "seven": ["S", "EH", "V", "AH", "N"],
    "eight": ["EY", "T"], "nine": ["N", "AY", "N"], "ten": ["T", "EH", "N"],
    "hundred": ["HH", "AH", "N", "D", "R", "AH", "D"], "thousand": ["TH", "AW", "Z", "AH", "N", "D"],
    "there": ["DH", "EH", "R"], "their": ["DH", "EH", "R"], "here": ["HH", "IH", "R"],
    "this": ["DH", "IH", "S"], "that": ["DH", "AE", "T"], "these": ["DH", "IY", "Z"],
    "those": ["DH", "OW", "Z"], "with": ["W", "IH", "DH"], "from": ["F", "R", "AH", "M"],
    "for": ["F", "AO", "R"], "of": ["AH", "V"], "to": ["T", "UW"], "and": ["AE", "N", "D"],
    "or": ["AO", "R"], "but": ["B", "AH", "T"], "not": ["N", "AA", "T"],
    "can": ["K", "AE", "N"], "can't": ["K", "AE", "N", "T"], "could": ["K", "UH", "D"],
    "would": ["W", "UH", "D"], "should": ["SH", "UH", "D"], "know": ["N", "OW"],
    "through": ["TH", "R", "UW"], "though": ["DH", "OW"], "thought": ["TH", "AO", "T"],
    "people": ["P", "IY", "P", "AH", "L"], "water": ["W", "AO", "T", "ER"],
    "time": ["T", "AY", "M"], "date": ["D", "EY", "T"], "help": ["HH", "EH", "L", "P"],
    "offline": ["AO", "F", "L", "AY", "N"], "local": ["L", "OW", "K", "AH", "L"],
    "doing": ["D", "UW", "IH", "NG"], "well": ["W", "EH", "L"],
    "little": ["L", "IH", "T", "AH", "L"], "once": ["W", "AH", "N", "S"],
    "upon": ["AH", "P", "AA", "N"], "named": ["N", "EY", "M", "D"],
}

_VOWELS = set("aeiouy")

_DIGRAPH_RULES = (
    ("tion", ["SH", "AH", "N"]),
    ("sion", ["ZH", "AH", "N"]),
    ("igh", ["AY"]),
    ("ough", ["AO"]),
    ("eigh", ["EY"]),
    ("tch", ["CH"]),
    ("dge", ["JH"]),
    ("ch", ["CH"]),
    ("sh", ["SH"]),
    ("th", ["TH"]),
    ("ph", ["F"]),
    ("wh", ["W"]),
    ("ng", ["NG"]),
    ("qu", ["K", "W"]),
    ("ck", ["K"]),
    ("ee", ["IY"]),
    ("ea", ["IY"]),
    ("oo", ["UW"]),
    ("ou", ["AW"]),
    ("ow", ["OW"]),
    ("ai", ["EY"]),
    ("ay", ["EY"]),
    ("oi", ["OY"]),
    ("oy", ["OY"]),
    ("au", ["AO"]),
    ("aw", ["AO"]),
    ("ar", ["AA", "R"]),
    ("er", ["ER"]),
    ("ir", ["ER"]),
    ("ur", ["ER"]),
    ("or", ["AO", "R"]),
)

_SINGLE_CONSONANTS: Dict[str, List[str]] = {
    "b": ["B"], "d": ["D"], "f": ["F"], "h": ["HH"], "j": ["JH"],
    "k": ["K"], "l": ["L"], "m": ["M"], "n": ["N"], "p": ["P"],
    "r": ["R"], "s": ["S"], "t": ["T"], "v": ["V"], "w": ["W"],
    "x": ["K", "S"], "z": ["Z"],
}

_SHORT_VOWELS: Dict[str, List[str]] = {
    "a": ["AE"], "e": ["EH"], "i": ["IH"], "o": ["AA"], "u": ["AH"], "y": ["IY"],
}
_LONG_VOWELS: Dict[str, List[str]] = {
    "a": ["EY"], "e": ["IY"], "i": ["AY"], "o": ["OW"], "u": ["UW"], "y": ["AY"],
}


def word_to_phonemes(word: str) -> List[str]:
    """Convert a single lowercase English word into a list of ARPAbet phonemes."""
    w = word.lower().strip("'")
    if not w:
        return []
    if w in _LEXICON:
        return list(_LEXICON[w])
    if word.lower() in _LEXICON:
        return list(_LEXICON[word.lower()])

    # Strip possessive/plural "'s" cleanly
    if word.lower().endswith("'s") and len(word) > 2:
        return word_to_phonemes(word[:-2]) + ["Z"]

    phones: List[str] = []
    i = 0
    n = len(w)
    has_silent_e = n >= 3 and w.endswith("e") and w[-2] not in _VOWELS and any(c in _VOWELS for c in w[:-1])

    while i < n:
        ch = w[i]
        # Skip silent trailing 'e'
        if has_silent_e and i == n - 1:
            break
        # Skip silent 'k' in kn-, 'w' in wr-, 'g' in gn-
        if i == 0 and n >= 3 and w[:2] in ("kn", "gn", "wr"):
            i += 1
            continue
        # Collapse double consonants (e.g. "tt" -> "T")
        if i + 1 < n and w[i + 1] == ch and ch not in _VOWELS:
            i += 1
            continue

        matched = False
        for pat, p_out in _DIGRAPH_RULES:
            if w.startswith(pat, i):
                phones.extend(p_out)
                i += len(pat)
                matched = True
                break
        if matched:
            continue

        nxt = w[i + 1] if i + 1 < n else ""
        if ch == "c":
            phones.append("S" if nxt in ("e", "i", "y") else "K")
        elif ch == "g":
            phones.append("JH" if nxt in ("e", "i", "y") else "G")
        elif ch == "y":
            if i == 0:
                phones.append("Y")
            elif n <= 3 or (i == n - 1 and not any(c in "aeiou" for c in w[:-1])):
                phones.append("AY")
            else:
                phones.append("IY")
        elif ch in _SHORT_VOWELS:
            # Open-syllable or silent-e lengthening heuristic
            if has_silent_e and i == n - 3:
                phones.extend(_LONG_VOWELS[ch])
            elif i == n - 1 and ch in ("e", "o"):
                phones.extend(_LONG_VOWELS[ch])
            else:
                phones.extend(_SHORT_VOWELS[ch])
        elif ch in _SINGLE_CONSONANTS:
            phones.extend(_SINGLE_CONSONANTS[ch])
        i += 1

    return phones or ["AH"]


def text_to_phonemes(text: str, add_eos: bool = True) -> List[str]:
    """Normalize English text and convert it into an ARPAbet + punctuation sequence."""
    clean = normalize_for_speech(text).lower()
    if not clean:
        return ["<eos>"] if add_eos else []

    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[.,!?\-]", clean)
    seq: List[str] = []
    for idx, tok in enumerate(tokens):
        if tok in (".", ",", "!", "?", "-"):
            seq.append(tok)
        else:
            if seq and seq[-1] not in (" ", "-"):
                seq.append(" ")
            seq.extend(word_to_phonemes(tok))
    if add_eos:
        seq.append("<eos>")
    return seq


def build_phoneme_vocab_map(vocab: Optional[List[str]] = None) -> Dict[str, int]:
    items = vocab if vocab is not None else PHONEME_VOCAB
    return {tok: idx for idx, tok in enumerate(items)}


def encode_phonemes(text: str, vocab_map: Optional[Dict[str, int]] = None, add_eos: bool = True) -> torch.Tensor:
    """Convert text to phoneme token ID tensor for SVA-TTS v5."""
    vmap = vocab_map if vocab_map is not None else build_phoneme_vocab_map()
    unk_id = vmap.get("<unk>", 1)
    phones = text_to_phonemes(text, add_eos=add_eos)
    ids = [vmap.get(p, unk_id) for p in phones]
    if not ids:
        ids = [unk_id]
    return torch.tensor(ids, dtype=torch.long)
