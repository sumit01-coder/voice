/** Server-side natural human voice synthesis (TTS), speech transcription (ASR), and chat via @google/genai. */

import { GoogleGenAI, ThinkingLevel } from '@google/genai';

import { parseWavMetadata } from './audioSynth';

let sharedAi: GoogleGenAI | null = null;
let sharedTtsAi: GoogleGenAI | null = null;

export function isNeuralVoiceConfigured(): boolean {
  return Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim().length > 0);
}

function getAiClient(): GoogleGenAI {
  if (!sharedAi) {
    sharedAi = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return sharedAi;
}

function getTtsAiClient(): GoogleGenAI {
  if (!sharedTtsAi) {
    // speechMetadata and speechConfig require v1beta on @google/genai 3.x
    sharedTtsAi = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      apiVersion: 'v1beta',
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return sharedTtsAi;
}

export async function synthesizeHumanSpeechWav(
  text: string,
  voiceName = 'Kore',
): Promise<{ wav: Buffer; durationSec: number; sampleRate: number }> {
  const ttsAi = getTtsAiClient();
  const response = await ttsAi.models.generateContent({
    model: 'gemini-3.8-flash-lite-tts',
    contents: [
      {
        role: 'user',
        parts: [
          {
            text,
            speechMetadata: {
              style: 'Clear, warm, natural human English voice assistant',
            },
          },
        ],
      },
    ],
    config: {
      responseModalities: ['AUDIO'],
      speechConfig: {
        voiceConfig: {
          prebuiltVoiceConfig: { voiceName },
        },
      },
    },
  });

  const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
  if (!base64Audio) {
    throw new Error('Neural TTS returned no audio data');
  }

  // Unary gemini-3.8-flash-lite-tts returns a complete 24kHz mono 16-bit WAV file
  const wav = Buffer.from(base64Audio, 'base64');
  const meta = parseWavMetadata(wav);
  return {
    wav,
    durationSec: meta.durationSec,
    sampleRate: meta.sampleRate,
  };
}

export async function transcribeHumanAudioWav(wavBuffer: Buffer): Promise<string> {
  const ai = getAiClient();
  const response = await ai.models.generateContent({
    model: 'gemini-3.5-transcribe',
    contents: {
      parts: [
        {
          inlineData: {
            mimeType: 'audio/wav',
            data: wavBuffer.toString('base64'),
          },
        },
        {
          text: 'Transcribe the spoken English audio accurately. Return only the transcribed words without commentary.',
        },
      ],
    },
  });

  return (response.text ?? '').trim();
}

export async function generateConversationalReply(contextPrompt: string): Promise<string> {
  const ai = getAiClient();
  const response = await ai.models.generateContent({
    model: 'gemini-4-hydrogen',
    contents: contextPrompt,
    config: {
      systemInstruction:
        'You are SVA, a friendly, clear English voice assistant. Answer naturally in 1 to 3 concise spoken sentences. Avoid markdown formatting, bullet points, code fences, or emojis so your answer sounds natural when spoken aloud.',
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
    },
  });

  return (response.text ?? '').trim();
}
