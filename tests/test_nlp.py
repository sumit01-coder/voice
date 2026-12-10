"""Unit and integration tests for SVA-NLP (normalizer, G2P, analyzer, dialogue)."""

from __future__ import annotations

import torch

from memory.conversation import ConversationMemory
from nlp import (
    PHONEME_VOCAB,
    DialogueManager,
    SVANLPAnalyzer,
    encode_phonemes,
    normalize_for_speech,
    restore_punctuation,
    segment_clauses,
    text_to_phonemes,
)


def test_text_normalizer_spoken_forms():
    assert "one hundred twenty three" in normalize_for_speech("123")
    assert "first" in normalize_for_speech("1st")
    assert "twenty five dollars and fifty cents" in normalize_for_speech("$25.50")
    assert "fifty percent" in normalize_for_speech("50%")
    assert "doctor smith" in normalize_for_speech("Dr. Smith").lower()
    assert "three thirty p m" in normalize_for_speech("3:30 pm").lower()


def test_phonemizer_and_encoding():
    phones = text_to_phonemes("Hello, how are you?", add_eos=True)
    assert phones[-1] == "<eos>"
    assert "HH" in phones and "OW" in phones
    ids = encode_phonemes("Voice assistant 2", add_eos=True)
    assert ids.dtype == torch.long
    assert ids.numel() > 4
    assert int(ids[-1].item()) == PHONEME_VOCAB.index("<eos>")


def test_nlp_analyzer_intent_entities_sentiment():
    nlp = SVANLPAnalyzer()
    res_math = nlp.analyze("what is 12 times 4")
    assert res_math.intent == "math"
    assert "math_expressions" in res_math.entities

    res_greet = nlp.analyze("hello good morning")
    assert res_greet.intent == "greeting"
    assert res_greet.sentiment == "positive"

    res_neg = nlp.analyze("there is still some buzz and unclear noise")
    assert res_neg.sentiment == "negative"

    assert restore_punctuation("how are you") == "How are you?"
    assert restore_punctuation("i am fine") == "I am fine."

    clauses = segment_clauses("Hello there! This is a very clear sentence, and it splits cleanly at punctuation.", max_chars=45)
    assert all(len(c) <= 45 for c in clauses)
    assert len(clauses) >= 2


def test_dialogue_manager_offline_capabilities():
    mem = ConversationMemory(max_turns=10)
    dm = DialogueManager()

    reply_greet, a1 = dm.respond("Hello!", mem, lambda p: "unused")
    assert a1.intent == "greeting"
    assert "Hello" in reply_greet

    reply_math, a2 = dm.respond("What is 15 * 3?", mem, lambda p: "unused")
    assert a2.intent == "math"
    assert "45" in reply_math

    reply_id, a3 = dm.respond("Who are you?", mem, lambda p: "unused")
    assert a3.intent == "identity"
    assert "SVA" in reply_id

    reply_mem, a4 = dm.respond("What did I just say?", mem, lambda p: "unused")
    assert a4.intent == "memory_recall"
    assert "Who are you" in reply_mem

    reply_brain, _ = dm.respond("Tell me a story about a cat.", mem, lambda p: f"{p} A small cat ran home. And then")
    assert reply_brain == "A small cat ran home."
