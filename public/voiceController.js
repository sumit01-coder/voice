/**
 * Pure deterministic Voice Turn & Pause Analysis State Machine for SVA Studio.
 * Shared directly between browser UI (/public/index.html) and Node unit tests.
 */

export class VoiceTurnController {
  /**
   * @param {object} [options]
   * @param {number} [options.pauseThresholdMs=1500] Silence duration before auto-sending
   * @param {number} [options.minMidPauseMs=400] Minimum silence counted as a visible mid-sentence pause
   * @param {number} [options.vadSpeechRms=0.015] RMS threshold considered active speech
   */
  constructor(options = {}) {
    this.pauseThresholdMs = options.pauseThresholdMs ?? 1500;
    this.minMidPauseMs = options.minMidPauseMs ?? 400;
    this.vadSpeechRms = options.vadSpeechRms ?? 0.015;

    /** @type {'idle' | 'listening' | 'speaking_user' | 'pausing' | 'ai_thinking' | 'ai_speaking'} */
    this.state = 'idle';
    this.continuousMode = false;

    /** @type {Array<{ text: string, pauseBeforeMs: number }>} */
    this.committedSegments = [];
    this.interimText = '';
    this.lastSpeechAtMs = null;
    this.pauseElapsedMs = 0;
    this.currentRms = 0;
    this.pendingPauseMs = 0;
  }

  setPauseThresholdMs(ms) {
    const clamped = Math.max(600, Math.min(5000, Math.round(Number(ms) || 1500)));
    this.pauseThresholdMs = clamped;
  }

  startSession(nowMs) {
    this.continuousMode = true;
    this.resetTurnBuffer();
    this.state = 'listening';
    this.lastSpeechAtMs = null;
    return this.getSnapshot();
  }

  stopSession() {
    this.continuousMode = false;
    this.resetTurnBuffer();
    this.state = 'idle';
    return this.getSnapshot();
  }

  resetTurnBuffer() {
    this.committedSegments = [];
    this.interimText = '';
    this.lastSpeechAtMs = null;
    this.pauseElapsedMs = 0;
    this.pendingPauseMs = 0;
  }

  getFullTranscript() {
    const parts = this.committedSegments.map((s) => s.text).filter(Boolean);
    if (this.interimText.trim()) {
      parts.push(this.interimText.trim());
    }
    return parts.join(' ').replace(/\s+/g, ' ').trim();
  }

  /**
   * Called whenever live speech-to-text delivers updated final/interim words.
   * If the user had paused briefly and resumed speaking, records the pause duration
   * and cancels auto-send so the full thought stays together.
   */
  onSpeechTranscript({ finalText = '', interimText = '' }, nowMs) {
    if (!this.continuousMode || this.state === 'ai_thinking' || this.state === 'ai_speaking') {
      return this.getSnapshot();
    }

    const cleanFinal = String(finalText || '').trim();
    const cleanInterim = String(interimText || '').trim();
    const hadContentBefore = this.getFullTranscript().length > 0;
    const hasIncoming = cleanFinal.length > 0 || cleanInterim.length > 0;

    if (hasIncoming) {
      // Detect resume after a noticeable pause so UI can mark where the user paused
      if (hadContentBefore && this.pauseElapsedMs >= this.minMidPauseMs) {
        this.pendingPauseMs = Math.max(this.pendingPauseMs, this.pauseElapsedMs);
      }
      this.pauseElapsedMs = 0;
      this.lastSpeechAtMs = nowMs;
      this.state = 'speaking_user';
    }

    if (cleanFinal) {
      this.committedSegments.push({
        text: cleanFinal,
        pauseBeforeMs: this.committedSegments.length > 0 ? this.pendingPauseMs : 0,
      });
      this.pendingPauseMs = 0;
    }

    this.interimText = cleanInterim;
    return this.getSnapshot();
  }

  /**
   * Called periodically with microphone RMS audio level (Voice Activity Detection).
   * Keeps pause timer reset while the user is actively voicing words.
   */
  onAudioLevel(rms, nowMs) {
    this.currentRms = Math.max(0, Math.min(1, Number(rms) || 0));
    if (!this.continuousMode || this.state === 'ai_thinking' || this.state === 'ai_speaking') {
      return this.getSnapshot();
    }

    const hasTranscript = this.getFullTranscript().length > 0;
    if (this.currentRms >= this.vadSpeechRms) {
      if (hasTranscript && this.pauseElapsedMs >= this.minMidPauseMs) {
        this.pendingPauseMs = Math.max(this.pendingPauseMs, this.pauseElapsedMs);
      }
      this.lastSpeechAtMs = nowMs;
      this.pauseElapsedMs = 0;
      if (hasTranscript || this.state === 'listening') {
        this.state = 'speaking_user';
      }
    }
    return this.getSnapshot();
  }

  /**
   * Advance the pause analysis clock. Returns `{ shouldSend, turn, snapshot }`.
   * When the user has spoken text and remains paused for `pauseThresholdMs`,
   * emits `shouldSend: true` with the full transcript and pause analytics.
   */
  tick(nowMs) {
    if (!this.continuousMode || this.state === 'ai_thinking' || this.state === 'ai_speaking') {
      return { shouldSend: false, turn: null, snapshot: this.getSnapshot() };
    }

    const transcript = this.getFullTranscript();
    if (!transcript || this.lastSpeechAtMs === null) {
      this.pauseElapsedMs = 0;
      return { shouldSend: false, turn: null, snapshot: this.getSnapshot() };
    }

    // If user is currently producing strong audio energy, don't advance silence timer
    if (this.currentRms >= this.vadSpeechRms) {
      this.lastSpeechAtMs = nowMs;
      this.pauseElapsedMs = 0;
      this.state = 'speaking_user';
      return { shouldSend: false, turn: null, snapshot: this.getSnapshot() };
    }

    const elapsed = Math.max(0, nowMs - this.lastSpeechAtMs);
    this.pauseElapsedMs = elapsed;

    if (elapsed >= 250) {
      this.state = 'pausing';
    }

    if (elapsed >= this.pauseThresholdMs) {
      // Flush any trailing interim text as a final segment
      const segments = [...this.committedSegments];
      if (this.interimText.trim()) {
        segments.push({
          text: this.interimText.trim(),
          pauseBeforeMs: segments.length > 0 ? this.pendingPauseMs : 0,
        });
      }
      const midPauses = segments
        .filter((s) => s.pauseBeforeMs >= this.minMidPauseMs)
        .map((s) => Math.round((s.pauseBeforeMs / 1000) * 10) / 10);

      const turn = {
        text: transcript,
        segments,
        finalPauseSec: Math.round((elapsed / 1000) * 10) / 10,
        midPausesSec: midPauses,
      };

      this.resetTurnBuffer();
      this.state = 'ai_thinking';
      return { shouldSend: true, turn, snapshot: this.getSnapshot() };
    }

    return { shouldSend: false, turn: null, snapshot: this.getSnapshot() };
  }

  onAiSpeakingStart() {
    if (this.continuousMode) {
      this.state = 'ai_speaking';
    }
    return this.getSnapshot();
  }

  /**
   * Called after the AI finishes speaking its reply (or on error).
   * Automatically re-arms listening if hands-free mode is still active.
   */
  onAiTurnComplete() {
    this.resetTurnBuffer();
    this.state = this.continuousMode ? 'listening' : 'idle';
    return this.getSnapshot();
  }

  /**
   * User interrupts AI playback to speak again immediately.
   */
  interruptAiAndListen() {
    this.continuousMode = true;
    this.resetTurnBuffer();
    this.state = 'listening';
    return this.getSnapshot();
  }

  getSnapshot() {
    const transcript = this.getFullTranscript();
    const pauseProgress =
      transcript && this.pauseThresholdMs > 0
        ? Math.max(0, Math.min(1, this.pauseElapsedMs / this.pauseThresholdMs))
        : 0;
    return {
      state: this.state,
      continuousMode: this.continuousMode,
      transcript,
      segments: [...this.committedSegments],
      interimText: this.interimText,
      pendingPauseMs: this.pendingPauseMs,
      pauseElapsedMs: this.pauseElapsedMs,
      pauseElapsedSec: Math.round((this.pauseElapsedMs / 1000) * 10) / 10,
      pauseThresholdMs: this.pauseThresholdMs,
      pauseThresholdSec: Math.round((this.pauseThresholdMs / 1000) * 10) / 10,
      pauseProgress,
      rms: this.currentRms,
    };
  }
}
