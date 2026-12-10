# SVA Studio — Local Voice AI Platform

Offline English voice AI studio running on Node.js + Express + TypeScript, migrated from the original Python SVA platform.

## Architecture
- **SVA-ASR**: Browser WAV PCM capture + local WAV audio analyzer (`/api/audio`)
- **SVA-NLP**: Offline spoken-form text normalizer, ARPAbet G2P phonemizer, Naive Bayes intent classifier, sentiment & entity extractor, clause segmenter (`src/sva/`)
- **SVA-Brain & Dialogue**: Local conversation memory, math solver, time/date, name & history recall, and offline story/response engine (`src/sva/dialogue.ts`)
- **SVA-TTS**: Phoneme-timed formant WAV audio synthesizer (`src/sva/audioSynth.ts`, served at `/api/latest.wav`)
- **SVA Studio UI**: Obsidian, Cobalt, and Light themes with interactive 3D canvas orb and aurora waves (`public/index.html`)

## Quick Start
```bash
npm install
npm run dev
```

## Testing & Verification
```bash
npm test
npm run build
```
