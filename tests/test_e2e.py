"""End-to-end integration tests for SVA Phases 7-9 (Memory, Loader, Pipeline, CLI)."""

from __future__ import annotations

from pathlib import Path

import torch

from inference.model_loader import SVAModelBundle, load_sva_models
from inference.pipeline import SVAPipeline
from memory.conversation import ConversationMemory
from memory.storage import LocalStorage


def test_conversation_memory_turns_and_eviction() -> None:
    memory = ConversationMemory(max_turns=3)
    memory.add_turn("user", "hello")
    memory.add_turn("assistant", "hi there")
    memory.add_turn("user", "how are you")
    memory.add_turn("assistant", "doing well")

    turns = memory.get_turns()
    assert len(turns) == 3
    assert turns[0] == ("assistant", "hi there")
    assert turns[-1] == ("assistant", "doing well")

    context = memory.format_context()
    assert "user: how are you" in context
    assert context.endswith("assistant:")


def test_local_storage_sqlite_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "sva_test.db"
    storage = LocalStorage(db_path=db_path)

    storage.save_turn("user", "hello sva", session_id="s1")
    storage.save_turn("assistant", "hello human", session_id="s1")
    storage.save_turn("user", "other session", session_id="s2")

    s1_turns = storage.get_turns(session_id="s1")
    assert s1_turns == [("user", "hello sva"), ("assistant", "hello human")]

    limited = storage.get_turns(session_id="s1", limit=1)
    assert limited == [("assistant", "hello human")]

    storage.clear_session("s1")
    assert storage.get_turns(session_id="s1") == []
    assert storage.get_turns(session_id="s2") == [("user", "other session")]


def test_pipeline_process_text_e2e() -> None:
    bundle = load_sva_models(checkpoints_dir=None, device="cpu")
    assert isinstance(bundle, SVAModelBundle)

    memory = ConversationMemory(max_turns=10)
    pipeline = SVAPipeline(bundle=bundle, memory=memory, max_new_tokens=8)

    response_text, response_waveform = pipeline.process_text("hello")
    assert isinstance(response_text, str)
    assert len(response_text) > 0
    assert isinstance(response_waveform, torch.Tensor)
    assert response_waveform.numel() > 0
    assert len(memory) == 2
    assert memory.get_turns()[0][0] == "user"
    assert memory.get_turns()[1][0] == "assistant"


def test_pipeline_nlp_math_and_status_e2e() -> None:
    bundle = load_sva_models(checkpoints_dir=None, device="cpu")
    pipeline = SVAPipeline(bundle=bundle, memory=ConversationMemory(max_turns=10), max_new_tokens=8)
    reply, wav = pipeline.process_text("What is 7 plus 8?")
    assert "15" in reply
    assert pipeline.last_analysis is not None
    assert pipeline.last_analysis.intent == "math"
    assert wav.numel() > 0


def test_pipeline_process_audio_e2e() -> None:
    bundle = load_sva_models(checkpoints_dir=None, device="cpu")
    memory = ConversationMemory(max_turns=10)
    pipeline = SVAPipeline(bundle=bundle, memory=memory, max_new_tokens=8)

    # 1 second of synthetic 16 kHz audio
    synthetic_waveform = torch.randn(16000) * 0.1
    recognized_text, response_text, response_waveform = pipeline.process_audio(synthetic_waveform)

    assert isinstance(recognized_text, str)
    assert len(recognized_text) > 0
    assert isinstance(response_text, str)
    assert len(response_text) > 0
    assert isinstance(response_waveform, torch.Tensor)
    assert response_waveform.numel() > 0
    assert len(memory) == 2
