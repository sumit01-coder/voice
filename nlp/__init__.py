"""SVA-NLP: Offline English text normalization, phonemization, intent/entity analysis, and dialogue grounding."""

from nlp.analyzer import NLPAnalysis, SVANLPAnalyzer, extract_entities, restore_punctuation, segment_clauses
from nlp.dialogue import DialogueManager
from nlp.phonemizer import PHONEME_VOCAB, build_phoneme_vocab_map, encode_phonemes, text_to_phonemes, word_to_phonemes
from nlp.text_normalizer import int_to_words, normalize_for_speech, ordinal_to_words

__all__ = [
    "DialogueManager",
    "NLPAnalysis",
    "PHONEME_VOCAB",
    "SVANLPAnalyzer",
    "build_phoneme_vocab_map",
    "encode_phonemes",
    "extract_entities",
    "int_to_words",
    "normalize_for_speech",
    "ordinal_to_words",
    "restore_punctuation",
    "segment_clauses",
    "text_to_phonemes",
    "word_to_phonemes",
]
