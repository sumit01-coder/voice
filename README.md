# SVA Studio — Local & Neural Voice AI Platform

SVA Studio is a full-stack English voice AI workspace built on **Node.js, Express, TypeScript**, and an interactive **HTML5 Canvas** frontend. It combines a deterministic offline NLP and dialogue engine with optional server-side neural speech recognition, reasoning, and human voice synthesis, hands-free pause-aware voice turns, and persistent local + Firebase Firestore conversation history.

---

## Key Capabilities

- **Hands-Free Live Voice Conversation**: Speak naturally in English with real-time speech-to-text, live microphone volume metering, configurable silence auto-send (`1.0s` / `1.5s` / `2.0s` / `3.0s`), inline mid-sentence pause chips (`pause 0.7s`), automatic AI voice reply, and automatic re-listening (plus instant `Speak Again` interruption).
- **Natural Human Speech (Zero Synthetic Buzz)**: Synthesizes natural 24 kHz human English audio via server-side neural TTS when `GEMINI_API_KEY` is configured, and falls back seamlessly to the browser's highest-quality native human English voice (`window.speechSynthesis`).
- **Hybrid Offline + Neural Intelligence**: Fast local NLP (text normalization, ARPAbet G2P phonemization, Naive Bayes intent classification, sentiment & entity extraction) and local dialogue memory work offline, with optional conversational enhancement when a server API key is present.
- **Continual Deep Learning & Online ML**: Every conversation turn trains a pure-TypeScript 3-layer neural MLP (`128→64→32→12`, `10,732` trainable weights) via online backpropagation, Experience Replay, and Elastic Weight Consolidation (EWC) regularization—automatically extracting user facts/preferences, learning custom answers from `Helpful` / `Teach` feedback, and saving checkpoints to disk.
- **Persistent Conversation History & Cloud Sync**: Every text and voice turn (including mid-sentence pause metadata) is saved locally with instant search, inline rename, delete, and JSON export, plus optional Google Sign-In cloud sync via Firebase Firestore.
- **Responsive Multi-Device Studio UI**: Designed for phones, tablets, laptops, ultrawide monitors, and landscape viewports with `100dvh` safe-area ergonomics, a spring slide-over sidebar drawer, and three persisted visual themes (`Obsidian`, `Cobalt`, `Light`).

---

## Model & Pipeline Architecture

Every voice or text turn flows through the unified `SVAPipeline` (`src/sva/pipeline.ts`):

```text
User Speech / Text
   │
   ├─► [1] SVA-ASR & Voice Turn Controller (public/voiceController.js, /api/audio)
   │        • Live Web SpeechRecognition + Web Audio RMS metering
   │        • Tracks mid-sentence pauses (>= 400ms) & end-of-turn silence threshold
   │        • 16 kHz PCM WAV fallback → Server Neural ASR (gemini-3.5-transcribe)
   │
   ├─► [2] SVA-NLP Analyzer (src/sva/textNormalizer.ts, phonemizer.ts, analyzer.ts)
   │        • Spoken-form normalization (numbers, ordinals, currency, %, time)
   │        • English ARPAbet Grapheme-to-Phoneme (G2P) conversion
   │        • Naive Bayes intent classifier, sentiment scoring, entity & clause extraction
   │
   ├─► [3] SVA-Brain & Memory (src/sva/dialogue.ts, memory.ts, geminiVoice.ts)
   │        • 40-turn ConversationMemory with backend history hydration (/api/history/sync)
   │        • Local deterministic skills: greetings, math, time/date, name & recall, stories
   │        • Open-ended conversational upgrade via gemini-4-hydrogen (low-latency spoken style)
   │
   └─► [4] SVA-TTS Human Speech Output (src/sva/geminiVoice.ts, audioSynth.ts)
            • Server Neural TTS: gemini-3.8-flash-lite-tts ("Kore" voice, 24 kHz 16-bit WAV)
            • Offline / Fallback TTS: Browser SpeechSynthesis with natural English voice ranking
```

### Component & Model Breakdown

| Layer | Module(s) | Engine / Model | Role |
| :--- | :--- | :--- | :--- |
| **SVA-ASR** | `public/voiceController.js`, `src/sva/geminiVoice.ts` | Browser `SpeechRecognition` + `gemini-3.5-transcribe` | Streams live user speech into text, measures mid-sentence and end-of-turn pauses, and transcribes fallback 16 kHz WAV recordings. |
| **SVA-NLP** | `src/sva/textNormalizer.ts`, `phonemizer.ts`, `analyzer.ts` | Local Deterministic NLP & Naive Bayes | Normalizes written tokens into spoken English, generates ARPAbet phonemes, detects intent & confidence, extracts entities (such as user names), and scores sentiment. |
| **SVA-Brain** | `src/sva/dialogue.ts`, `src/sva/geminiVoice.ts` | Local Dialogue Engine (`21.1M` Transformer spec) + `gemini-4-hydrogen` | Handles fast offline intents (math, time, greetings, jokes, memory recall, creative prompts) and upgrades open-ended replies into concise 1–3 sentence spoken answers when `GEMINI_API_KEY` is configured. |
| **SVA-TTS** | `src/sva/geminiVoice.ts`, `src/sva/audioSynth.ts` | `gemini-3.8-flash-lite-tts` (`Kore`, 24 kHz WAV) / Web `SpeechSynthesis` | Generates warm, natural human English audio served at `/api/latest.wav` with zero buzzing artifacts, falling back automatically to native human browser speech. |
| **SVA-Memory** | `src/sva/memory.ts`, `public/historyStore.js`, `public/firebaseHistory.js` | Rolling 40-turn RAM + `localStorage` + Firebase Firestore | Retains active dialogue context on the server, persists full conversation threads locally, and syncs user-owned conversations securely to Firestore on Google Sign-In. |
| **SVA-Learner** | `src/sva/continualLearner.ts` | `128→64→32→12` Neural MLP + Experience Replay + EWC | Continuously learns from every conversation turn and user `Helpful`/`Teach` feedback using online backpropagation, semantic 32-dim neural embeddings, structured fact extraction, and persistent JSON weight checkpoints. |

### Continual Deep Learning & Online ML Engine

`ContinualLearner` (`src/sva/continualLearner.ts`) implements online continual learning directly from live conversations without external native ML runtimes:

1. **Feature Encoding (`128`-dim)**: Encodes word unigrams, word bigrams, character trigrams (FNV-1a signed hashing trick), and structural cues into an L2-normalized dense input vector.
2. **Deep Neural Architecture (`128 → 64 → 32 → 12`)**: Two ReLU hidden layers with He initialization (`10,732` trainable weights) feeding a 12-class Softmax intent head, while Layer 2 serves as a `32`-dim dense neural semantic embedding.
3. **Anti-Forgetting Online Backpropagation**: Every turn runs mini-batch SGD with momentum (`0.78`) mixing the new conversation sample with samples from a 240-item **Experience Replay Buffer**, regularized by an **EWC-style quadratic weight anchor** (`λ = 0.0025`) toward base pre-trained weights so SVA adapts continuously without forgetting core skills (`math`, `time_date`, `greeting`, `memory_recall`).
4. **Conversational Fact Extraction & Semantic Recall**: Automatically extracts preferences, locations, occupations, definitions, and notes from natural conversation (`"My favorite drink is iced matcha"`, `"I live in Tokyo"`, `"RAG means ..."`) and combines structured matching with hybrid lexical + 32-dim neural cosine similarity for taught Q&A corrections.
5. **Disk Checkpoints**: Automatically persists trained weights, replay samples, loss history, and learned memories to `data/sva-continual-model.json`.

### How Hands-Free Pause Detection Works

`VoiceTurnController` (`public/voiceController.js`) models continuous voice turns as an explicit state machine:

1. **`listening` → `speaking_user`**: Captures interim and finalized speech-to-text transcripts in real time while displaying your words immediately in the Live Voice Panel.
2. **Mid-Sentence Pause Tracking (`>= 400ms`)**: If you briefly pause mid-thought and then resume speaking before the auto-send threshold expires, SVA records the exact pause duration as an inline badge (`pause 0.7s`) and continues appending to the same turn.
3. **`pausing` → `ai_thinking`**: Once continuous silence reaches your selected threshold (`1.0s`, `1.5s`, `2.0s`, or `3.0s`), SVA automatically submits the complete transcript and pauses microphone recognition so the assistant does not hear itself.
4. **`ai_speaking` → `listening`**: After the AI reply finishes speaking, SVA automatically re-arms listening for your next turn—or you can interrupt immediately at any time with **Speak Again** or the mic button.

---

## Design System & Animation Architecture

SVA Studio is styled after flagship voice-first AI workspaces with strict contrast discipline, low visual noise, and hardware-accelerated motion (`public/index.html`).

### Visual Language & Themes

Three persisted themes (`localStorage` key `sva_studio_theme_v1`) built on semantic CSS custom properties:

- **Obsidian** *(Default)*: Deep slate canvas (`#07090F`), elevated sidebar (`#0B0E17`), hairline translucent borders (`rgba(255,255,255,0.085)`), crisp off-white typography (`#F8FAFC`), electric blue primary (`#3B82F6`), and acoustic emerald accent (`#10B981`).
- **Cobalt**: Deep midnight studio blue (`#050A17`) paired with sky-cyan (`#0EA5E9`) and emerald (`#22C55E`) accents.
- **Light**: Clean porcelain surface (`#F8FAFC`), crisp white panels (`#FFFFFF`), high-contrast ink text (`#0F172A`), and subtle slate borders (`#E2E8F0`).

### Typography & Hierarchy

- **UI Sans**: `Plus Jakarta Sans` (weights 400–700) for headlines, navigation, and message readability.
- **Technical Mono**: `JetBrains Mono` with `font-variant-numeric: tabular-nums` for live pause countdowns, audio latency, message counters, and timestamps so numbers never jitter as they update.
- **Unboxed Metadata Discipline**: Topbar status text, conversation counts, and Neural Stack statuses use clean unboxed typography with `·` separators rather than noisy pill capsules. Animated pulsing rings are reserved exclusively for active microphone recording/listening.

### Sidebar & Workspace Layout

The sidebar follows a top-to-bottom task hierarchy:
1. **Brand Lockup & Collapse Toggle**
2. **Primary `+ New Conversation` Action** immediately reachable at the top
3. **Primary Navigation** (`Home`, `Conversations` with live count, `Models`)
4. **Searchable `Recents` History** with inline search icon, active left accent bar, JSON export, and hover-reveal Rename/Delete controls (always visible with larger touch hitboxes on touch devices)
5. **Bottom Utility Dock**: Segmented 3-theme control, collapsible `Neural Stack`, and bottom-pinned `Local History / Cloud Sync` card

### Audio-Reactive Orb & Motion System

- **Volumetric Voice Orb (`#orbCanvas`)**: High-DPI 2D canvas sphere combining an adaptive radial aura, clipped 3D glass & plasma gradients, multi-harmonic internal voice ribbons, specular highlight, orbiting motes, and liquid audio-reactive halo rings:
  - **Idle**: Gentle sinusoidal breathing motion in blue/cyan/emerald.
  - **Listening**: Shifts to warm crimson/amber/blue with expanding concentric acoustic pulse ripples driven by live microphone RMS amplitude (`liveMicRms`).
  - **Thinking**: Accelerated harmonic plasma rotation and dual orbital rings.
  - **Speaking**: Real-time Web Audio `AnalyserNode` FFT frequency reactivity paired with expanding emerald ripples and an animated 4-bar equalizer badge.
- **Hero Aurora Band (`#ribbonCanvas`)**: Scoped to the upper hero zone below the topbar at reduced resolution with CSS blur and paced frame timing for smooth performance and battery efficiency.
- **Compositor-Only Micro-Interactions**: Message entrances (`msgIn`), panel reveals (`panelRise`), drawer slides (`cubic-bezier(0.16, 1, 0.3, 1)`), and tactile button presses animate strictly via `transform` and `opacity`, with complete `prefers-reduced-motion` support.

### Any-Device Responsiveness

| Breakpoint | Layout & Ergonomic Adaptations |
| :--- | :--- |
| **Desktop (`> 960px`)** | Persistent `280px` collapsible sidebar, 4-column feature cards, 3-column prompt suggestions, full topbar telemetry. |
| **Tablet (`<= 960px`)** | Spring off-canvas sidebar drawer (`min(86vw, 310px)`) over a frosted tap-to-close backdrop (`#sidebarBackdrop` + `Escape` key), `>= 44x44px` touch targets, 2-column feature and prompt grids. |
| **Mobile (`<= 720px`)** | `100dvh` viewport height with `env(safe-area-inset-*)` notch/gesture-bar padding, `52px` topbar with quick New Chat icon, compact 2-column touch feature grid, `90%` max-width message bubbles, responsive wrapping Live Voice Panel. |
| **Small Phones (`<= 480px`)** | Circular icon-only Send button (`44x44px`) maximizing text input width, `126px` hero orb, single-column prompt cards, zero horizontal overflow. |
| **Landscape (`max-height: 540px`)** | Compact `96px` orb and condensed hero spacing so the composer and stage remain unobstructed in short viewports. |

---

## API Reference

| Method & Route | Description |
| :--- | :--- |
| `GET /api/status` | Returns runtime status, active voice mode (`neural_wav` or `browser_speech`), model metadata, sample rate, and active memory turn count. |
| `POST /api/chat` | Accepts `{ "text": "..." }`, runs NLP + Dialogue/Brain + TTS, and returns assistant text, NLP metadata, `audio_mode`, `audio_url`, duration, and latency. |
| `POST /api/audio` | Accepts raw WAV audio (`audio/wav`, optional `x-transcript` header), transcribes speech, runs the dialogue pipeline, and returns the spoken reply. |
| `GET /api/latest.wav` | Streams the most recent 24 kHz neural TTS WAV buffer (`Cache-Control: no-store`). |
| `POST /api/history/sync` | Hydrates server-side `ConversationMemory` and remembered user details when reopening a saved conversation. |
| `POST /api/clear` | Clears active server-side dialogue memory and audio buffer for a fresh conversation. |
| `GET /api/learning/status` | Returns neural MLP architecture, training steps, cross-entropy loss curve, base retention accuracy, replay buffer count, learned facts, and taught replies. |
| `POST /api/learning/feedback` | Accepts `{ userText, replyText?, betterReply?, rating }` to reinforce helpful replies or teach SVA a custom response via immediate multi-step replay backpropagation. |
| `POST /api/learning/train` | Runs full Experience Replay consolidation epochs over the replay buffer and saves the updated neural checkpoint. |
| `POST /api/learning/reset` | Resets online continual weights back to the base pre-trained checkpoint. |

---

## Project Structure

```text
.
├── server.ts                  # Express server, API routes, static hosting (port 3000)
├── public/
│   ├── index.html             # SVA Studio UI, themes, responsive CSS, Canvas Orb & Learning Drawer
│   ├── voiceController.js     # Hands-free voice turn state machine & pause duration analyzer
│   ├── historyStore.js        # Local conversation history store (search, rename, delete, export)
│   └── firebaseHistory.js     # Firebase Auth (Google Sign-In) & Firestore Cloud Sync
├── src/sva/
│   ├── pipeline.ts            # Unified SVA voice/text pipeline, continual learning & memory hydration
│   ├── continualLearner.ts    # Pure-TS 128→64→32→12 Neural MLP, Replay, EWC & semantic memory
│   ├── geminiVoice.ts         # Server-side @google/genai TTS, ASR, and conversational replies
│   ├── analyzer.ts            # Offline Naive Bayes intent, sentiment, entity & clause analyzer
│   ├── dialogue.ts            # Local dialogue manager, math/time/memory/story engine
│   ├── memory.ts              # Rolling 40-turn conversation memory
│   ├── textNormalizer.ts      # Written-to-spoken English normalizer
│   ├── phonemizer.ts          # English ARPAbet G2P phonemizer
│   ├── audioSynth.ts          # WAV header/RMS parser & spoken duration estimator
│   └── sva.test.ts            # Unit tests for NLP, continual ML, dialogue, voice pauses & history
├── firestore.rules            # Hardened user-scoped Firestore security rules
├── firestore.rules.test.ts    # Security rules invariant & adversarial payload tests
└── firebase-blueprint.json    # Firestore data model & collection schema
```

---

## Quick Start

### 1. Install Dependencies

```bash
npm install
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` (already ignored by `.gitignore`) to configure optional server-side neural voice and Firebase cloud sync without committing any keys to git:

```env
PORT=3000
GEMINI_API_KEY=your_gemini_api_key_here

FIREBASE_PROJECT_ID=your_project_id
FIREBASE_APP_ID=your_app_id
FIREBASE_API_KEY=your_firebase_web_api_key
FIREBASE_AUTH_DOMAIN=your_project.firebaseapp.com
FIREBASE_DATABASE_ID=your_firestore_database_id
FIREBASE_STORAGE_BUCKET=your_project.firebasestorage.app
FIREBASE_MESSAGING_SENDER_ID=your_sender_id
```

> Both `.env` and `firebase-applet-config.json` are listed in `.gitignore` so credentials are never committed. Without `GEMINI_API_KEY`, SVA Studio automatically runs in **offline local NLP/dialogue + native browser human voice** mode with zero configuration required.

### 3. Start the Development Server

```bash
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## Testing & Verification

```bash
# Run TypeScript type-check & build verification
npm run build
npm run lint

# Run all SVA pipeline, NLP, voice pause, and history unit tests
npm test

# Lint and test Firebase Firestore security rules
npx eslint firestore.rules
npx tsx --test firestore.rules.test.ts
```
