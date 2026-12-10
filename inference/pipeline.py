"""Unified offline voice assistant pipeline: Audio -> ASR -> NLP -> Memory -> Brain -> TTS -> Audio."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from inference.model_loader import SVAModelBundle
from memory.conversation import ConversationMemory
from models.brain.generate import generate_text
from models.tts.vocoder import clean_waveform
from nlp.analyzer import NLPAnalysis, SVANLPAnalyzer, restore_punctuation, segment_clauses
from nlp.dialogue import DialogueManager

_DEFAULT_ASR_VOCAB = ["<blank>", " "] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["'"]


class SVAPipeline:
    """End-to-end offline SVA pipeline with integrated SVA-NLP."""

    def __init__(
        self,
        bundle: SVAModelBundle,
        memory: Optional[ConversationMemory] = None,
        max_new_tokens: int = 24,
        nlp: Optional[SVANLPAnalyzer] = None,
        dialogue: Optional[DialogueManager] = None,
    ) -> None:
        self.bundle = bundle
        self.memory = memory if memory is not None else ConversationMemory(max_turns=20)
        self.max_new_tokens = max_new_tokens
        self.nlp = nlp if nlp is not None else SVANLPAnalyzer()
        self.dialogue = dialogue if dialogue is not None else DialogueManager(analyzer=self.nlp)
        self.last_analysis: Optional[NLPAnalysis] = None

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
        return restore_punctuation(text) if text else "Hello."

    def _brain_generate(self, prompt: str) -> str:
        return generate_text(
            model=self.bundle.brain,
            tokenizer=self.bundle.tokenizer,
            prompt=prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=0.8,
            top_k=20,
            repetition_penalty=1.15,
            stop_on_eos=True,
        )

    def _generate_reply(self, user_text: str) -> str:
        reply, analysis = self.dialogue.respond(
            user_text=user_text,
            memory=self.memory,
            brain_generate_fn=self._brain_generate,
        )
        self.last_analysis = analysis
        return reply

    @torch.no_grad()
    def _synthesize(self, text: str) -> torch.Tensor:
        chunks = segment_clauses(text, max_chars=90)
        if not chunks:
            chunks = ["okay"]
        if len(chunks) == 1:
            wav = self.bundle.tts.synthesize(chunks[0]).cpu()
            return clean_waveform(wav, sample_rate=getattr(self.bundle.tts, "sample_rate", 22050))
        sr = getattr(self.bundle.tts, "sample_rate", 22050)
        wavs = []
        pause = torch.zeros(1, int(sr * 0.12))
        for i, chunk in enumerate(chunks):
            w = self.bundle.tts.synthesize(chunk).cpu()
            if w.dim() == 1:
                w = w.unsqueeze(0)
            w = clean_waveform(w, sample_rate=sr)
            wavs.append(w)
            if i < len(chunks) - 1:
                wavs.append(pause)
        return torch.cat(wavs, dim=-1)

    def process_text(self, text: str) -> Tuple[str, torch.Tensor]:
        """Process text input through NLP -> Memory -> Brain -> TTS."""
        response_text = self._generate_reply(text)
        response_waveform = self._synthesize(response_text)
        return response_text, response_waveform

    def process_audio(self, waveform: torch.Tensor) -> Tuple[str, str, torch.Tensor]:
        """Process audio waveform through ASR -> NLP -> Memory -> Brain -> TTS."""
        recognized_text = self._recognize(waveform)
        response_text, response_waveform = self.process_text(recognized_text)
        return recognized_text, response_text, response_waveform
