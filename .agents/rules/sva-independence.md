---
trigger: always_on
---

# SVA Independence & Scope Rules

- **Zero External AI**: Never call ChatGPT, Gemini, Claude, Whisper, ElevenLabs, or any pretrained external model weights in SVA inference or training code.
- **v1.0 Scope**: Keep SVA v1.0 focused on **English** until all modules (`SVA-ASR`, `SVA-Brain`, `SVA-TTS`, `SVA-Memory`) pass offline verification.
- **Gate Discipline**: Every phase follows `Build -> Train -> Test (pytest) -> Git Commit`.
