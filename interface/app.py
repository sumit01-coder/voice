"""Local offline web UI server for SVA (Self-developed Voice AI)."""
import io
import json
import os
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch

from inference import SVAPipeline, load_sva_models
from memory import ConversationMemory

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

print("Loading SVA models offline...")
BUNDLE = load_sva_models(checkpoints_dir=str(ROOT / "checkpoints"), device="cpu")
MEMORY = ConversationMemory(max_turns=6)
PIPELINE = SVAPipeline(BUNDLE, memory=MEMORY)
print("SVA models loaded.")


def _to_wav_bytes(wav) -> np.ndarray:
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    return np.asarray(wav, dtype=np.float32).squeeze()


def _nlp_payload() -> dict:
    a = PIPELINE.last_analysis
    if a is None:
        return {}
    return {
        "intent": a.intent,
        "confidence": a.intent_confidence,
        "sentiment": a.sentiment,
        "entities": a.entities,
        "normalized_text": a.normalized_text,
    }


class SVAHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            html = (TEMPLATES_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/status":
            self._send_json({
                "status": "online",
                "mode": "100% Offline Local",
                "brain_params": sum(p.numel() for p in BUNDLE.brain.parameters()),
                "tts_model": type(BUNDLE.tts).__name__,
                "vocoder_model": type(BUNDLE.tts.neural_vocoder).__name__ if getattr(BUNDLE.tts, "neural_vocoder", None) else "GriffinLim",
                "nlp_enabled": True,
                "vocab_size": BUNDLE.tokenizer.vocab_size,
                "turns": len(MEMORY),
            })
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        elif self.path.startswith("/api/latest.wav"):
            wav_path = Path(tempfile.gettempdir()) / "sva_latest.wav"
            if wav_path.exists():
                data = wav_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if self.path == "/api/chat":
            try:
                t0 = time.perf_counter()
                payload = json.loads(raw.decode("utf-8"))
                text = payload.get("text", "").strip()
                if not text:
                    return self._send_json({"error": "Empty text"}, status=400)
                reply, wav = PIPELINE.process_text(text)
                arr = _to_wav_bytes(wav)
                wav_path = Path(tempfile.gettempdir()) / "sva_latest.wav"
                sf.write(str(wav_path), arr, 22050, format="WAV")
                elapsed = round(time.perf_counter() - t0, 2)
                return self._send_json({
                    "user": text,
                    "assistant": reply,
                    "nlp": _nlp_payload(),
                    "audio_url": "/api/latest.wav",
                    "duration_s": round(len(arr) / 22050.0, 2),
                    "latency_s": elapsed,
                })
            except Exception as exc:
                return self._send_json({"error": str(exc)}, status=500)
        elif self.path == "/api/audio":
            try:
                t0 = time.perf_counter()
                audio_np, sr = sf.read(io.BytesIO(raw), dtype="float32")
                if audio_np.ndim > 1:
                    audio_np = audio_np.mean(axis=1)
                if sr != 16000 and len(audio_np) > 0:
                    target_len = max(1, int(round(len(audio_np) * 16000.0 / sr)))
                    x_old = np.linspace(0.0, 1.0, len(audio_np), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
                    audio_np = np.interp(x_new, x_old, audio_np).astype(np.float32)
                peak = float(np.max(np.abs(audio_np))) if len(audio_np) else 0.0
                if peak > 1e-4:
                    audio_np = (audio_np / peak) * 0.9
                recognized, reply, wav = PIPELINE.process_audio(torch.from_numpy(audio_np))
                arr = _to_wav_bytes(wav)
                wav_path = Path(tempfile.gettempdir()) / "sva_latest.wav"
                sf.write(str(wav_path), arr, 22050, format="WAV")
                elapsed = round(time.perf_counter() - t0, 2)
                return self._send_json({
                    "user": recognized,
                    "assistant": reply,
                    "nlp": _nlp_payload(),
                    "audio_url": "/api/latest.wav",
                    "duration_s": round(len(arr) / 22050.0, 2),
                    "latency_s": elapsed,
                })
            except Exception as exc:
                return self._send_json({"error": str(exc)}, status=500)
        elif self.path == "/api/clear":
            MEMORY.clear()
            PIPELINE.dialogue.user_name = None
            return self._send_json({"cleared": True})
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        pass


def main():
    port = int(os.environ.get("SVA_PORT", "8000"))
    server = HTTPServer(("127.0.0.1", port), SVAHandler)
    print(f"SVA Web UI running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
