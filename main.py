"""CLI entry point for the offline SVA (Self-developed Voice AI) assistant."""

from __future__ import annotations

import argparse
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from inference.model_loader import load_sva_models
from inference.pipeline import SVAPipeline
from memory.conversation import ConversationMemory


def _load_wav(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return torch.from_numpy(data)


def _save_wav(path: Path, waveform: torch.Tensor, sample_rate: int = 22050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = waveform.detach().cpu().squeeze().numpy()
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVA Offline Voice Assistant CLI")
    parser.add_argument("--mode", choices=["text", "audio"], required=True, help="Input mode")
    parser.add_argument("--input", required=True, help="Input text string or path to WAV file")
    parser.add_argument("--output", default=None, help="Optional output WAV file path")
    parser.add_argument("--checkpoints", default=None, help="Optional checkpoints directory")
    parser.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    bundle = load_sva_models(checkpoints_dir=args.checkpoints, device=args.device)
    pipeline = SVAPipeline(bundle=bundle, memory=ConversationMemory(max_turns=20))

    if args.mode == "text":
        response_text, response_waveform = pipeline.process_text(args.input)
        print(f"Assistant: {response_text}")
    else:
        waveform = _load_wav(Path(args.input))
        recognized_text, response_text, response_waveform = pipeline.process_audio(waveform)
        print(f"Recognized: {recognized_text}")
        print(f"Assistant: {response_text}")

    if args.output:
        out_path = Path(args.output)
        _save_wav(out_path, response_waveform, sample_rate=bundle.tts.sample_rate)
        print(f"Saved audio to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
