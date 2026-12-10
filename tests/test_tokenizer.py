"""Tests for SVA-Tokenizer (EnglishNormalizer and BPETokenizer)."""

from pathlib import Path

from tokenizer import BPETokenizer, EnglishNormalizer


SAMPLE_CORPUS = [
    "Hello world! This is a test of the voice AI tokenizer.",
    "The quick brown fox jumps over the lazy dog.",
    "Voice AI systems need clean text normalization and tokenization.",
    "Testing repeated words: hello hello world world test test.",
]


def test_normalizer_nfc_whitespace_and_lowercase() -> None:
    norm = EnglishNormalizer(lowercase=True)
    # 'e\u0301' is NFD for 'é'
    text = "  Cafe\u0301   WORLD \n\t  test  "
    assert norm.normalize(text) == "café world test"

    norm_case = EnglishNormalizer(lowercase=False)
    assert norm_case.normalize("  Hello   World  ") == "Hello World"


def test_bpe_train_and_round_trip() -> None:
    tok = BPETokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=80)

    assert tok.vocab_size <= 80
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.bos_id == 2
    assert tok.eos_id == 3

    sample = "Hello world! Testing the voice AI tokenizer."
    ids = tok.encode(sample)
    decoded = tok.decode(ids)
    assert decoded == sample


def test_special_tokens_padding_and_truncation() -> None:
    tok = BPETokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=60)

    ids_with_special = tok.encode("hello world", add_special_tokens=True)
    assert ids_with_special[0] == tok.bos_id
    assert ids_with_special[-1] == tok.eos_id
    assert tok.decode(ids_with_special, skip_special_tokens=True) == "hello world"

    padded = tok.encode("hello", add_special_tokens=True, max_length=20, pad=True)
    assert len(padded) == 20
    assert padded[-1] == tok.pad_id

    truncated = tok.encode("hello world this is a long sentence", max_length=5, pad=False)
    assert len(truncated) == 5


def test_unknown_characters() -> None:
    tok = BPETokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=60)

    ids = tok.encode("hello §¶")
    assert tok.unk_id in ids


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    tok = BPETokenizer(normalizer=EnglishNormalizer(lowercase=True))
    tok.train(SAMPLE_CORPUS, vocab_size=75)

    saved_path = tok.save(tmp_path)
    assert saved_path.name == "vocabulary.json"
    assert saved_path.exists()

    loaded = BPETokenizer.load(tmp_path)
    assert loaded.token_to_id == tok.token_to_id
    assert loaded.merges == tok.merges
    assert loaded.normalizer.lowercase is True

    text = "Hello World! Voice AI test."
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == "hello world! voice ai test."
