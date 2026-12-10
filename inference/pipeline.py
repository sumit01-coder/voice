"""Unified offline voice assistant pipeline: Audio -> ASR -> Memory -> Brain -> TTS -> Audio."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from inference.model_loader import SVAModelBundle
from memory.conversation import ConversationMemory
from models.brain.generate import generate_text

_DEFAULT_ASR_VOCAB = ["<blank>", " "] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["'"]


class SVAPipeline:
    """End-to-end offline SVA pipeline."""

    def __init__(
        self,
        bundle: SVAModelBundle,
        memory: Optional[ConversationMemory] = None,
        max_new_tokens: int = 24,
    ) -> None:
        self.bundle = bundle
        self.memory = memory if memory is not None else ConversationMemory(max_turns=20)
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def _recognize(self, waveform: torch.Tensor) -> str:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.bundle.device, dtype=torch.float32)
        wav_lens = torch.tensor([waveform.size(-1)], dtype=torch.long, device=self.bundle.device)
        log_probs, out_lengths = self.bundle.asr(waveform, waveform_lengths=wav_lens)
        decoded = self.bundle.asr.decoder.greedy_decode(
            log_probs,
            lengths=out_lengths,
            vocab=_DEFAULT_ASR_VOCAB,
        )
        text = decoded[0].strip() if decoded else ""
        return text if text else "hello"

    def _generate_reply(self, user_text: str) -> str:
        self.memory.add_turn("user", user_text)
        prompt = self.memory.format_context()
        full_output = generate_text(
            model=self.bundle.brain,
            tokenizer=self.bundle.tokenizer,
            prompt=prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=0.8,
            top_k=20,
        )
        lower_out = full_output.lower()
        marker = "assistant:"
        if full_output.startswith(prompt):
            reply = full_output[len(prompt) :].strip()
        elif marker in lower_out:
            idx = lower_out.rfind(marker) + len(marker)
            reply = full_output[idx:].strip()
        else:
            reply = full_output.strip()
        if not reply:
            reply = "okay"
        self.memory.add_turn("assistant", reply)
        return reply

    @torch.no_grad()
    def _synthesize(self, text: str) -> torch.Tensor:
        import re

        # Chunk into <=90 char clauses so AttentionTTSModel stays in its trained window
        parts = [p.strip() for p in re.split(r"(?<=[.!?,])\s+", text.strip()) if p.strip()]
        chunks = []
        for p in parts:
            while len(p) > 90:
                cut = p.rfind(" ", 0, 90)
                cut = cut if cut > 20 else 90
                chunks.append(p[:cut].strip())
                p = p[cut:].strip()
            if p:
                chunks.append(p)
        if not chunks:
            chunks = ["okay"]
        if len(chunks) == 1:
            return self.bundle.tts.synthesize(chunks[0]).cpu()
        wavs = []
        pause = torch.zeros(1, int(22050 * 0.12))
        for i, chunk in enumerate(chunks):
            w = self.bundle.tts.synthesize(chunk).cpu()
            if w.dim() == 1:
                w = w.unsqueeze(0)
            wavs.append(w)
            if i < len(chunks) - 1:
                wavs.append(pause)
        return torch.cat(wavs, dim=-1)

    def process_text(self, text: str) -> Tuple[str, torch.Tensor]:
        """Process text input through Memory -> Brain -> TTS."""
        response_text = self._generate_reply(text)
        response_waveform = self._synthesize(response_text)
        return response_text, response_waveform

    def process_audio(self, waveform: torch.Tensor) -> Tuple[str, str, torch.Tensor]:
        """Process audio waveform through ASR -> Memory -> Brain -> TTS."""
        recognized_text = self._recognize(waveform)
        response_text, response_waveform = self.process_text(recognized_text)
        return recognized_text, response_text, response_waveform
