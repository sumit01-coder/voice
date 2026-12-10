/** Pure TypeScript WAV inspection, encoding, and speech-duration utilities for SVA audio. */

export const TTS_SAMPLE_RATE = 24000;

export interface WavMetadata {
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  durationSec: number;
  rms: number;
}

export function encodePcm16Wav(samples: Float32Array, sampleRate: number): Buffer {
  const dataSize = samples.length * 2;
  const buf = Buffer.alloc(44 + dataSize);

  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);

  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const intVal = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    buf.writeInt16LE(intVal, 44 + i * 2);
  }

  return buf;
}

/**
 * Parse RIFF/WAVE header metadata and RMS energy from a WAV audio buffer.
 */
export function parseWavMetadata(raw: Buffer): WavMetadata {
  if (raw.length < 44 || raw.toString('ascii', 0, 4) !== 'RIFF' || raw.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('Invalid WAV audio buffer');
  }
  const channels = raw.readUInt16LE(22) || 1;
  const sampleRate = raw.readUInt32LE(24) || 16000;
  const bitsPerSample = raw.readUInt16LE(34) || 16;
  const bytesPerSample = Math.max(1, bitsPerSample / 8);

  // Locate the 'data' chunk if extra chunks precede it
  let dataOffset = 44;
  let dataBytes = Math.max(0, raw.length - 44);
  let pos = 12;
  while (pos + 8 <= raw.length) {
    const chunkId = raw.toString('ascii', pos, pos + 4);
    const chunkSize = raw.readUInt32LE(pos + 4);
    if (chunkId === 'data') {
      dataOffset = pos + 8;
      dataBytes = Math.min(chunkSize, Math.max(0, raw.length - dataOffset));
      break;
    }
    pos += 8 + chunkSize + (chunkSize % 2);
  }

  const totalSamples = Math.floor(dataBytes / bytesPerSample);
  const frameCount = Math.floor(totalSamples / channels);
  const durationSec = Math.round((frameCount / sampleRate) * 100) / 100;

  let sumSq = 0;
  let count = 0;
  if (bitsPerSample === 16 && totalSamples > 0) {
    const step = Math.max(1, Math.floor(totalSamples / 4000));
    for (let i = 0; i < totalSamples; i += step) {
      const bytePos = dataOffset + i * 2;
      if (bytePos + 2 > raw.length) break;
      const sample = raw.readInt16LE(bytePos) / 32768;
      sumSq += sample * sample;
      count += 1;
    }
  }
  const rms = count > 0 ? Math.round(Math.sqrt(sumSq / count) * 10000) / 10000 : 0;

  return {
    sampleRate,
    channels,
    bitsPerSample,
    durationSec,
    rms,
  };
}

/**
 * Estimate natural human spoken duration in seconds (~2.5 words/sec) for browser SpeechSynthesis.
 */
export function estimateSpokenDurationSec(text: string): number {
  const words = (text || '').trim().split(/\s+/).filter(Boolean).length;
  if (words === 0) return 0.5;
  return Math.round(Math.max(0.8, words / 2.5) * 100) / 100;
}
