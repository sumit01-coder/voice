"""Offline model loader for SVA-Tokenizer, SVA-ASR, SVA-Brain, and SVA-TTS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import torch

from models.asr.train import SVAASRModel, load_checkpoint as load_asr_checkpoint
from models.brain.transformer import SVABrainLM
from models.tts.attention_tts import AttentionTTSModel
from models.tts.train import SVATTSModel, load_checkpoint as load_tts_checkpoint
from models.tts.vocoder import NeuralVocoder, NeuralVocoderV5
from nlp.phonemizer import PHONEME_VOCAB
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
    if ckpt_dir is not None:
        for fname in ("vocabulary.json", "tokenizer.json"):
            if (ckpt_dir / fname).exists():
                return BPETokenizer.load(ckpt_dir / fname)
    tokenizer = BPETokenizer()
    tokenizer.train(_SEED_CORPUS, vocab_size=128)
    return tokenizer


def _remap_kaggle_brain_state(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map Kaggle train_sva_brain_kaggle.py keys to SVABrainLM keys if needed."""
    if "tok_emb.weight" not in sd:
        return sd
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k == "tok_emb.weight":
            mapped["embedding.token_emb.weight"] = v
        elif k == "pos_emb.weight":
            mapped["embedding.pos_emb.weight"] = v
        elif ".attn.mask" in k:
            continue
        else:
            nk = (
                k.replace(".attn.qkv.", ".attn.qkv_proj.")
                .replace(".attn.proj.", ".attn.out_proj.")
                .replace(".mlp.", ".ffn.")
            )
            mapped[nk] = v
    return mapped


def _load_brain(ckpt_dir: Optional[Path], tokenizer: BPETokenizer, device: str) -> SVABrainLM:
    if ckpt_dir is not None and (ckpt_dir / "brain.pt").exists():
        raw = torch.load(ckpt_dir / "brain.pt", map_location=device, weights_only=True)
        sd = raw["model_state_dict"] if "model_state_dict" in raw else raw
        sd = _remap_kaggle_brain_state(sd)
        vocab_size, d_model = sd["embedding.token_emb.weight"].shape
        max_seq_len = sd["embedding.pos_emb.weight"].shape[0]
        d_ff = sd["blocks.0.ffn.0.weight"].shape[0]
        n_layers = sum(1 for k in sd if k.endswith(".ln1.weight"))
        has_bias = "blocks.0.attn.qkv_proj.bias" in sd
        brain_cfg = {
            "vocab_size": vocab_size,
            "n_layers": n_layers,
            "n_heads": max(4, d_model // 64),
            "d_model": d_model,
            "d_ff": d_ff,
            "max_seq_len": max_seq_len,
            "dropout": 0.0,
            "qkv_bias": has_bias,
        }
        brain = SVABrainLM(brain_cfg).to(device)
        brain.load_state_dict(sd, strict=False)
        return brain

    brain_cfg = {
        "vocab_size": tokenizer.vocab_size,
        "n_layers": 2,
        "n_heads": 4,
        "d_model": 128,
        "d_ff": 256,
        "max_seq_len": 128,
        "dropout": 0.0,
    }
    return SVABrainLM(brain_cfg).to(device)


def _remap_kaggle_tts_state(sd: Dict[str, torch.Tensor], target_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map Kaggle train_sva_tts_kaggle.py v2 keys to SVATTSModel keys if needed."""
    if "text_encoder.emb.weight" not in sd:
        return sd
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k == "text_encoder.emb.weight":
            n_vocab = target_sd["text_encoder.embedding.weight"].shape[0]
            mapped["text_encoder.embedding.weight"] = v[:n_vocab, :]
        elif k == "text_encoder.pos.pe":
            max_len = target_sd["text_encoder.pos_encoding.pe"].shape[1]
            mapped["text_encoder.pos_encoding.pe"] = v[:, :max_len, :]
        elif k == "acoustic_model.pos.pe":
            continue
        else:
            nk = k.replace("acoustic_model.decoder.", "acoustic_model.mel_decoder.")
            if nk in target_sd and target_sd[nk].shape == v.shape:
                mapped[nk] = v
    return mapped


def load_sva_models(
    checkpoints_dir: Optional[Union[str, Path]] = None,
    device: str = "cpu",
) -> SVAModelBundle:
    """Load SVA models from `checkpoints_dir`, or initialize fresh weights if absent."""
    ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else None

    tokenizer = _init_tokenizer(ckpt_dir)

    asr = SVAASRModel().to(device)
    if ckpt_dir is not None and (ckpt_dir / "asr.pt").exists():
        try:
            load_asr_checkpoint(ckpt_dir / "asr.pt", asr, map_location=device)
        except RuntimeError:
            print("Skipping incompatible asr.pt (architecture mismatch; awaiting v2 checkpoint)")
    asr.eval()

    brain = _load_brain(ckpt_dir, tokenizer, device)
    brain.eval()

    att_ckpt = None
    if ckpt_dir is not None:
        for fname in ("tts_acoustic_v5.pt", "tts_acoustic_v4.pt", "tts_attention.pt"):
            if (ckpt_dir / fname).exists():
                att_ckpt = ckpt_dir / fname
                break

    if att_ckpt is not None:
        raw_att = torch.load(att_ckpt, map_location=device, weights_only=True)
        att_sd = raw_att["model_state_dict"] if "model_state_dict" in raw_att else raw_att
        emb_vocab = int(att_sd["emb.weight"].shape[0]) if "emb.weight" in att_sd else 35
        use_phonemes = (emb_vocab == len(PHONEME_VOCAB)) or bool(
            isinstance(raw_att, dict) and raw_att.get("use_phonemes", False)
        )
        tts = AttentionTTSModel(vocab_size=emb_vocab, use_phonemes=use_phonemes).to(device)
        tts.load_state_dict(att_sd)

        if (ckpt_dir / "vocoder_v5.pt").exists():
            raw_voc = torch.load(ckpt_dir / "vocoder_v5.pt", map_location=device, weights_only=True)
            voc_sd = raw_voc["model_state_dict"] if "model_state_dict" in raw_voc else raw_voc
            voc = NeuralVocoderV5().to(device)
            voc.load_state_dict(voc_sd)
            voc.eval()
            tts.neural_vocoder = voc
        elif (ckpt_dir / "vocoder_v4.pt").exists():
            raw_voc = torch.load(ckpt_dir / "vocoder_v4.pt", map_location=device, weights_only=True)
            voc_sd = raw_voc["model_state_dict"] if "model_state_dict" in raw_voc else raw_voc
            voc = NeuralVocoder().to(device)
            voc.load_state_dict(voc_sd)
            voc.eval()
            tts.neural_vocoder = voc
        tts.eval()
    else:
        tts = SVATTSModel().to(device)
        if ckpt_dir is not None and (ckpt_dir / "tts.pt").exists():
            try:
                raw_tts = torch.load(ckpt_dir / "tts.pt", map_location=device, weights_only=True)
                tts_sd = raw_tts["model_state_dict"] if "model_state_dict" in raw_tts else raw_tts
                if "text_encoder.emb.weight" in tts_sd:
                    tts_sd = _remap_kaggle_tts_state(tts_sd, tts.state_dict())
                    tts.load_state_dict(tts_sd, strict=False)
                else:
                    load_tts_checkpoint(ckpt_dir / "tts.pt", tts)
                tts.vocoder_trained = True
            except RuntimeError:
                print("Skipping incompatible tts.pt")
        tts.eval()

    return SVAModelBundle(
        tokenizer=tokenizer,
        asr=asr,
        brain=brain,
        tts=tts,
        device=device,
    )
