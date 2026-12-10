# SVA (Self-developed Voice AI) — Complete English v1.0 Roadmap & Implementation Plan

## 1. Scope & Independence Rules
- **Language Scope (v1.0)**: **English only** (multilingual Hindi/Gujarati deferred to v2.0).
- **Zero External AI**: No ChatGPT, Gemini, Claude, Whisper, ElevenLabs, or pretrained LLM/ASR/TTS weights.
- **Allowed**: NumPy, PyTorch (as tensor/autograd reference & GPU backend), open datasets with verified licenses, and our own trained weights.
- **Gatekeeping Rule**: Every phase must pass **Build → Train (smoke/full) → Test (`pytest`) → Git Commit** before moving to the next phase.

---

## 2. Subagent Team Assignments

| Subagent Role | Responsibility | Owned Directories |
| :--- | :--- | :--- |
| **ML Engine Architect** | Custom `Tensor`, `autograd`, `layers`, `activations`, `losses`, `optimizers`, `checkpoint` | `engine/`, `tests/test_engine.py` |
| **Tokenizer & Data Engineer** | English text normalizer, BPE tokenizer, dataset manifests, train/val/test splits | `tokenizer/`, `datasets/`, `tests/test_tokenizer.py` |
| **SVA-Brain LLM Engineer** | Custom Transformer decoder (10M params), attention, training loop, text generation | `models/brain/`, `configs/brain_config.yaml`, `tests/test_brain.py` |
| **SVA-ASR Speech Engineer** | Audio DSP, Mel spectrogram, Acoustic Encoder, CTC Decoder, WER/CER evaluation | `audio/`, `models/asr/`, `evaluation/asr_metrics.py`, `configs/asr_config.yaml` |
| **SVA-TTS Synthesis Engineer** | English phoneme/text encoder, acoustic model, neural vocoder, MOS/RTF evaluation | `models/tts/`, `evaluation/tts_metrics.py`, `configs/tts_config.yaml` |
| **Integration & QA Engineer** | Unified pipeline (`Audio → Text → Brain → TTS`), local memory, desktop/web UI, E2E offline test | `inference/`, `memory/`, `interface/`, `main.py`, `tests/test_e2e.py` |

---

## 3. Phased Implementation Plan & Gate Checks

### Phase 0: Repository & Git Initialization (Completed)
- **Tasks**: `git init`, `.gitignore`, `requirements.txt`, directory scaffolding, initial commit.
- **Gate Check**: `git status` clean, `main` branch created.

### Phase 1 & 2: SVA ML Engine (`sva_engine` v0.1) — Months 1–2
- **Build**:
  - `engine/tensor.py` & `engine/autograd.py`: Tensor wrapper with computational graph & reverse-mode autodiff.
  - `engine/layers.py`: `Linear`, `Embedding`, `LayerNorm`.
  - `engine/activations.py`: `ReLU`, `GELU`, `Softmax`.
  - `engine/losses.py`: `MSELoss`, `CrossEntropyLoss`.
  - `engine/optimizers.py`: `SGD`, `Adam`, `AdamW`.
  - `engine/checkpoint.py`: Save/load model state dicts.
- **Train (Smoke)**: Train a 2-layer MLP on synthetic XOR / spiral dataset from random initialization.
- **Test**: `pytest tests/test_engine.py` (gradient checks, loss convergence, checkpoint round-trip).
- **Git Commit**: `feat(engine): implement SVA ML engine v0.1 with autograd and tests`

### Phase 3: English Tokenizer (`SVA-Tokenizer`) — Month 3
- **Build**:
  - `tokenizer/normalizer.py`: Lowercasing/Unicode NFC, punctuation spacing, whitespace cleanup.
  - `tokenizer/tokenizer.py`: Byte Pair Encoding (BPE) trainer, `encode()`, `decode()`, special tokens (`<pad>`, `<unk>`, `<bos>`, `<eos>`), padding/truncation.
- **Train**: Train BPE vocabulary on a clean English corpus and save `tokenizer/vocabulary.json`.
- **Test**: `pytest tests/test_tokenizer.py` (round-trip encode/decode, special tokens, unknown chars).
- **Git Commit**: `feat(tokenizer): implement English BPE tokenizer and normalizer`

### Phase 4: SVA-Brain (Custom 10M Transformer LLM) — Months 4–5
- **Build**: `models/brain/` (`embedding.py`, `attention.py`, `transformer.py`, `generate.py`, `train.py`) + `configs/brain_config.yaml` (6 layers, 8 heads, 512 dim, 512 context).
- **Train**: Next-token prediction with AdamW on English text dataset; log train/val loss & perplexity.
- **Test**: `pytest tests/test_brain.py` (forward pass shapes, causal mask, sampling generation, checkpoint save/load).
- **Git Commit**: `feat(brain): implement 10M Transformer LLM and training pipeline`

### Phase 5: SVA-ASR (English Speech Recognition) — Months 6–7
- **Build**: `audio/` (`preprocessing.py`, `spectrogram.py`) + `models/asr/` (`encoder.py`, `decoder.py`, `train.py`) + `evaluation/asr_metrics.py` (WER, CER).
- **Train**: Train on LibriSpeech / Common Voice English with CTC loss.
- **Test**: `pytest tests/test_asr.py` (Mel spectrogram shapes, CTC loss, greedy/beam decoding, WER calculation).
- **Git Commit**: `feat(asr): implement English ASR with Mel spectrogram and CTC`

### Phase 6: SVA-TTS (English Speech Generation) — Months 8–9
- **Build**: `models/tts/` (`text_encoder.py`, `acoustic_model.py`, `vocoder.py`, `train.py`) + `evaluation/tts_metrics.py`.
- **Train**: Train on LJSpeech (paired English audio + transcripts).
- **Test**: `pytest tests/test_tts.py` (text-to-mel shapes, vocoder waveform output, RTF check).
- **Git Commit**: `feat(tts): implement English TTS acoustic model and vocoder`

### Phase 7–9: Integration, Optimization & Local App — Months 10–12
- **Build**: `memory/` (`conversation.py`, `storage.py`), `inference/pipeline.py`, `interface/app.py`, `main.py`.
- **Test**: Offline E2E test (`Audio → SVA-ASR → SVA-Brain → SVA-TTS → Audio`) with no internet/API calls.
- **Git Commit**: `feat(app): integrate SVA v1.0 offline voice assistant`
