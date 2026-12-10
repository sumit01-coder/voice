"""Offline model loader for SVA-Tokenizer, SVA-ASR, SVA-Brain, and SVA-TTS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch

from models.asr.train import SVAASRModel, load_checkpoint as load_asr_checkpoint
from models.brain.transformer import SVABrainLM
from models.tts.train import SVATTSModel, load_checkpoint as load_tts_checkpoint
from tokenizer.tokenizer import BPETokenizer

_SEED_CORPUS = [
    "hello how are you today",
    "i am doing well thank you",
    "what is your name",
    "my name is sva voice assistant",
    "good morning good afternoon good evening",
    "please help me with this task",
    "yes no maybe okay sure",
]


@dataclass
class SVAModelBundle:
    """Container holding all initialized SVA models on the target device."""

    tokenizer: BPETokenizer
    asr: SVAASRModel
    brain: SVABrainLM
    tts: SVATTSModel
    device: str = "cpu"


def _init_tokenizer(ckpt_dir: Optional[Path]) -> BPETokenizer:
    tokenizer = BPETokenizer()
    if ckpt_dir is not None and (ckpt_dir / "tokenizer.json").exists():
        tokenizer.load(ckpt_dir / "tokenizer.json")
    else:
        tokenizer.train(_SEED_CORPUS, vocab_size=128)
    return tokenizer


def load_sva_models(
    checkpoints_dir: Optional[Union[str, Path]] = None,
    device: str = "cpu",
) -> SVAModelBundle:
    """Load SVA models from `checkpoints_dir`, or initialize fresh weights if absent."""
    ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else None

    tokenizer = _init_tokenizer(ckpt_dir)

    asr = SVAASRModel().to(device)
    if ckpt_dir is not None and (ckpt_dir / "asr.pt").exists():
        load_asr_checkpoint(ckpt_dir / "asr.pt", asr, map_location=device)
    asr.eval()

    brain_cfg = {
        "vocab_size": tokenizer.vocab_size,
        "n_layers": 2,
        "n_heads": 4,
        "d_model": 128,
        "d_ff": 256,
        "max_seq_len": 128,
        "dropout": 0.0,
    }
    brain = SVABrainLM(brain_cfg).to(device)
    if ckpt_dir is not None and (ckpt_dir / "brain.pt").exists():
        state = torch.load(ckpt_dir / "brain.pt", map_location=device, weights_only=True)
        brain.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    brain.eval()

    tts = SVATTSModel().to(device)
    if ckpt_dir is not None and (ckpt_dir / "tts.pt").exists():
        load_tts_checkpoint(ckpt_dir / "tts.pt", tts, map_location=device)
    tts.eval()

    return SVAModelBundle(
        tokenizer=tokenizer,
        asr=asr,
        brain=brain,
        tts=tts,
        device=device,
    )
