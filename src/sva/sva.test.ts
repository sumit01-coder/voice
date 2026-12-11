import test from 'node:test';
import assert from 'node:assert/strict';

import { SVANLPAnalyzer, extractEntities, restorePunctuation, segmentClauses } from './analyzer';
import { encodePcm16Wav, estimateSpokenDurationSec, parseWavMetadata } from './audioSynth';
import { DialogueManager, solveSimpleMath } from './dialogue';
import { ConversationMemory } from './memory';
import { textToPhonemes, wordToPhonemes } from './phonemizer';
import { SVAPipeline } from './pipeline';
import { intToWords, normalizeForSpeech, ordinalToWords } from './textNormalizer';
import { VoiceTurnController } from '../../public/voiceController.js';
import {
  ConversationHistoryStore,
  deriveConversationTitle,
  isValidEntityId,
} from '../../public/historyStore.js';

test('textNormalizer converts integers, ordinals, currency, percentages, and time', () => {
  assert.equal(intToWords(0), 'zero');
  assert.equal(intToWords(42), 'forty two');
  assert.equal(intToWords(1205), 'one thousand two hundred five');
  assert.equal(ordinalToWords(1), 'first');
  assert.equal(ordinalToWords(23), 'twenty third');
  assert.equal(
    normalizeForSpeech('Dr. Smith paid $12.50 at 9:05 am (85%).'),
    'doctor Smith paid twelve dollars and fifty cents at nine oh five a m eighty five percent.',
  );
});

test('phonemizer converts irregular words and sentences into ARPAbet tokens', () => {
  assert.deepEqual(wordToPhonemes('hello'), ['HH', 'AH', 'L', 'OW']);
  assert.deepEqual(wordToPhonemes('sva'), ['EH', 'S', 'V', 'IY', 'EY']);
  const seq = textToPhonemes('Hello SVA.');
  assert.ok(seq.includes('HH'));
  assert.equal(seq[seq.length - 1], '<eos>');
});

test('NLP analyzer detects intents, sentiment, entities, punctuation, and clauses', () => {
  const analyzer = new SVANLPAnalyzer();

  const mathRes = analyzer.analyze('what is 12 times 4');
  assert.equal(mathRes.intent, 'math');
  assert.equal(mathRes.intent_confidence, 0.98);
  assert.deepEqual(mathRes.entities.math_expressions, ['12 times 4']);

  const greetingRes = analyzer.analyze('hello good morning');
  assert.equal(greetingRes.intent, 'greeting');
  assert.equal(greetingRes.sentiment, 'positive');

  const nameEntities = extractEntities('My name is Alex');
  assert.deepEqual(nameEntities.person_names, ['Alex']);

  assert.equal(restorePunctuation('who are you'), 'Who are you?');
  assert.equal(restorePunctuation('once upon a time'), 'Once upon a time.');

  const clauses = segmentClauses('First sentence here. Second sentence is also concise.', 30);
  assert.ok(clauses.length >= 2);
});

test('DialogueManager handles math, name greeting, memory recall, jokes, preferences, and local stories', () => {
  assert.equal(solveSimpleMath('what is 12 times 4'), 'The answer is 48.');
  assert.equal(solveSimpleMath('10 divided by 0'), 'You cannot divide by zero.');

  const memory = new ConversationMemory(6);
  const dm = new DialogueManager();

  const nameTurn = dm.respond('My name is Alex', memory);
  assert.equal(nameTurn.reply, 'Nice to meet you, Alex!');

  const recallTurn = dm.respond('What did I just say?', memory);
  assert.equal(recallTurn.reply, 'You previously said: My name is Alex.');

  const greetTurn = dm.respond('Hello', memory);
  assert.match(greetTurn.reply, /Hello Alex!/);

  const favTurn = dm.respond('My favorite color is cobalt blue', memory);
  assert.match(favTurn.reply, /favorite color is cobalt blue/i);

  const storyTurn = dm.respond('Once upon a time', memory);
  assert.ok(storyTurn.reply.length > 40);
});

test('audioSynth parses WAV headers and estimates human spoken duration without generating buzz tones', () => {
  const tone = new Float32Array(24000);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = Math.sin((2 * Math.PI * 220 * i) / 24000) * 0.2;
  }
  const wav = encodePcm16Wav(tone, 24000);
  const meta = parseWavMetadata(wav);
  assert.equal(meta.sampleRate, 24000);
  assert.equal(meta.channels, 1);
  assert.equal(meta.durationSec, 1);
  assert.ok(meta.rms > 0.05);

  assert.ok(estimateSpokenDurationSec('Hello from SVA Studio.') >= 0.8);
});

test('VoiceTurnController tracks live speech, detects mid-sentence pauses, auto-sends on silence, and re-arms listening', () => {
  const ctrl = new VoiceTurnController({ pauseThresholdMs: 1500, minMidPauseMs: 400 });

  ctrl.startSession(1000);
  assert.equal(ctrl.state, 'listening');

  // User starts speaking
  ctrl.onSpeechTranscript({ finalText: 'Hello SVA' }, 1200);
  assert.equal(ctrl.state, 'speaking_user');
  assert.equal(ctrl.getFullTranscript(), 'Hello SVA');

  // User pauses for 700ms (< 1500ms threshold) — should NOT send yet
  const midTick = ctrl.tick(1900);
  assert.equal(midTick.shouldSend, false);
  assert.equal(midTick.snapshot.state, 'pausing');
  assert.equal(midTick.snapshot.pauseElapsedMs, 700);

  // User resumes speaking before threshold completes — pause resets & is recorded as a mid-sentence pause
  ctrl.onSpeechTranscript({ finalText: 'what is 8 times 7' }, 2000);
  assert.equal(ctrl.state, 'speaking_user');
  assert.equal(ctrl.pauseElapsedMs, 0);
  assert.equal(ctrl.getFullTranscript(), 'Hello SVA what is 8 times 7');
  assert.equal(ctrl.committedSegments.length, 2);
  assert.equal(ctrl.committedSegments[1].pauseBeforeMs, 700);

  // User pauses for full 1500ms -> automatically finalizes and sends turn
  const sendTick = ctrl.tick(3500);
  assert.equal(sendTick.shouldSend, true);
  assert.equal(sendTick.turn?.text, 'Hello SVA what is 8 times 7');
  assert.equal(sendTick.turn?.finalPauseSec, 1.5);
  assert.deepEqual(sendTick.turn?.midPausesSec, [0.7]);
  assert.equal(ctrl.state, 'ai_thinking');

  // While AI is speaking, stray speech is ignored; once AI finishes, listening automatically resumes
  ctrl.onAiSpeakingStart();
  assert.equal(ctrl.state, 'ai_speaking');
  ctrl.onSpeechTranscript({ interimText: 'echo' }, 4000);
  assert.equal(ctrl.getFullTranscript(), '');

  ctrl.onAiTurnComplete();
  assert.equal(ctrl.state, 'listening');
  assert.equal(ctrl.continuousMode, true);
});

test('SVAPipeline processes text without synthetic buzz audio and supports client transcript audio input', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  try {
    const pipeline = new SVAPipeline(6);
    assert.equal(pipeline.getStatus().turns, 0);

    const res = await pipeline.processText('Calculate 15 * 3');
    assert.equal(res.assistant, 'The answer is 45.');
    assert.equal(res.nlp.intent, 'math');
    assert.equal(res.audioMode, 'browser_speech');
    assert.equal(res.audioUrl, null);
    assert.equal(pipeline.latestWav, null);
    assert.equal(pipeline.getStatus().turns, 2);

    const sampleWav = encodePcm16Wav(new Float32Array(16000).fill(0.05), 16000);
    const audioRes = await pipeline.processAudio(sampleWav, 'What is 7 plus 8?');
    assert.equal(audioRes.user, 'What is 7 plus 8?');
    assert.equal(audioRes.assistant, 'The answer is 15.');

    pipeline.clear();
    assert.equal(pipeline.getStatus().turns, 0);
  } finally {
    if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
  }
});

test('ConversationHistoryStore persists conversations, voice segments, search, rename, delete, and cloud merge', () => {
  const backing = new Map<string, string>();
  const mockStorage = {
    getItem: (k: string) => backing.get(k) ?? null,
    setItem: (k: string, v: string) => {
      backing.set(k, v);
    },
  };

  const store = new ConversationHistoryStore('test_history', mockStorage);
  assert.equal(store.list().length, 0);
  assert.equal(deriveConversationTitle('  Hello SVA how are you today  '), 'Hello SVA how are you today');

  const conv1 = store.createConversation('My name is Alex', 1000);
  assert.equal(isValidEntityId(conv1.id), true);
  store.appendMessages(
    conv1.id,
    [
      {
        role: 'user',
        text: 'Hello SVA what is 8 times 7',
        metaText: '1 mid-pause · 1.5s pause',
        audioMode: '',
        segments: [
          { text: 'Hello SVA', pauseBeforeMs: 0 },
          { text: 'what is 8 times 7', pauseBeforeMs: 700 },
        ],
      },
      {
        role: 'assistant',
        text: 'The answer is 56.',
        metaText: 'NLP: math',
        audioMode: 'browser_speech',
      },
    ],
    1100,
  );

  const conv2 = store.createConversation('Tell me a joke', 2000);
  store.appendMessages(
    conv2.id,
    [
      { role: 'user', text: 'Tell me a joke', metaText: '', audioMode: '' },
      { role: 'assistant', text: 'Why do programmers prefer dark mode?', metaText: '', audioMode: 'browser_speech' },
    ],
    2100,
  );

  // Reload from mockStorage to confirm persistence across reloads
  const reloaded = new ConversationHistoryStore('test_history', mockStorage);
  assert.equal(reloaded.list().length, 2);
  assert.equal(reloaded.list('dark mode').length, 1);
  assert.equal(reloaded.list('dark mode')[0].id, conv2.id);

  // Voice segments preserved intact
  const restoredConv1 = reloaded.get(conv1.id);
  assert.equal(restoredConv1?.messages[0].segments?.length, 2);
  assert.equal(restoredConv1?.messages[0].segments?.[1].pauseBeforeMs, 700);

  // Rename and merge remote cloud summary
  reloaded.rename(conv1.id, 'Math & Voice Chat', 3000);
  assert.equal(reloaded.get(conv1.id)?.title, 'Math & Voice Chat');

  reloaded.mergeRemoteConversations([
    {
      id: 'conv_remote_1',
      title: 'Cloud Synced Chat',
      preview: 'Synced from another device',
      messageCount: 4,
      createdAtMs: 4000,
      updatedAtMs: 4500,
    },
  ]);
  assert.equal(reloaded.list().length, 3);
  assert.equal(reloaded.list()[0].id, 'conv_remote_1');

  // Delete conversation
  assert.equal(reloaded.delete(conv2.id), true);
  assert.equal(reloaded.list().length, 2);
});

test('SVAPipeline.hydrateHistory restores conversation memory and remembered user name', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  try {
    const pipeline = new SVAPipeline(40);
    const hydrated = pipeline.hydrateHistory([
      { role: 'user', text: 'My name is Maya' },
      { role: 'assistant', text: 'Nice to meet you, Maya!' },
      { role: 'user', text: 'My favorite color is emerald' },
      { role: 'assistant', text: 'Got it! I will remember that your favorite color is emerald.' },
    ]);
    assert.equal(hydrated, 4);
    assert.equal(pipeline.dialogue.userName, 'Maya');

    const greetRes = await pipeline.processText('Hello');
    assert.match(greetRes.assistant, /Maya/);
  } finally {
    if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
  }
});
