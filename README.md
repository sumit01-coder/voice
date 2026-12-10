# SVA — Self-Developed Voice AI (English v1.0)

Independent AI system built from scratch without pretrained weights or external AI APIs.

## Architecture
- **SVA-ASR**: Audio → Mel Spectrogram → Acoustic Encoder → CTC Decoder → Text
- **SVA-Brain**: English BPE Tokenizer → Custom Transformer Decoder → Text
- **SVA-TTS**: Text → Phoneme/Text Encoder → Acoustic Model → Neural Vocoder → Audio
- **SVA-Memory**: Local conversation context & storage

## Quick Start
```bash
pip install -r requirements.txt
pytest tests/
```
