/** Express web server for SVA Studio with natural human voice synthesis & speech recognition. */

import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { loadLocalEnvFile, resolveFirebaseClientConfig } from './src/sva/envConfig';
import { SVAPipeline } from './src/sva/pipeline';

loadLocalEnvFile();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PUBLIC_DIR = path.join(__dirname, 'public');

const app = express();
const pipeline = new SVAPipeline(40);

app.use(express.json({ limit: '1mb' }));

app.get(['/', '/index.html'], (_req, res) => {
  res.sendFile(path.join(PUBLIC_DIR, 'index.html'));
});

app.get('/api/firebase-config', (_req, res) => {
  const cfg = resolveFirebaseClientConfig(
    process.env,
    path.join(__dirname, 'firebase-applet-config.json'),
  );
  if (!cfg) {
    res.status(404).json({ error: 'Firebase configuration not set' });
    return;
  }
  res.setHeader('Cache-Control', 'no-store');
  res.json(cfg);
});

app.get('/api/status', (_req, res) => {
  res.json(pipeline.getStatus());
});

app.get('/api/latest.wav', (_req, res) => {
  if (!pipeline.latestWav) {
    res.status(404).json({ error: 'No neural WAV audio available for this turn' });
    return;
  }
  res.setHeader('Content-Type', 'audio/wav');
  res.setHeader('Content-Length', String(pipeline.latestWav.length));
  res.setHeader('Cache-Control', 'no-store');
  res.send(pipeline.latestWav);
});

app.post('/api/chat', async (req, res) => {
  try {
    const t0 = performance.now();
    const rawText = typeof req.body?.text === 'string' ? req.body.text : '';
    const text = rawText.trim();
    if (!text) {
      res.status(400).json({ error: 'Empty text' });
      return;
    }

    const result = await pipeline.processText(text);
    const elapsed = Math.round(((performance.now() - t0) / 1000) * 100) / 100;

    res.json({
      user: result.user,
      assistant: result.assistant,
      nlp: result.nlp,
      learning: result.learning,
      audio_mode: result.audioMode,
      audio_url: result.audioUrl,
      voice_notice: result.voiceNotice ?? null,
      duration_s: result.durationSec,
      latency_s: elapsed,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unexpected processing error';
    res.status(500).json({ error: message });
  }
});

app.post(
  '/api/audio',
  express.raw({ type: '*/*', limit: '15mb' }),
  async (req, res) => {
    try {
      const t0 = performance.now();
      const body = Buffer.isBuffer(req.body) ? req.body : Buffer.alloc(0);
      if (body.length < 44) {
        res.status(400).json({ error: 'Invalid or empty WAV audio payload' });
        return;
      }

      const rawHeader = req.headers['x-transcript'];
      const clientTranscript =
        typeof rawHeader === 'string' ? decodeURIComponent(rawHeader) : undefined;

      const result = await pipeline.processAudio(body, clientTranscript);
      const elapsed = Math.round(((performance.now() - t0) / 1000) * 100) / 100;

      res.json({
        user: result.user,
        assistant: result.assistant,
        nlp: result.nlp,
        learning: result.learning,
        audio_mode: result.audioMode,
        audio_url: result.audioUrl,
        voice_notice: result.voiceNotice ?? null,
        duration_s: result.durationSec,
        latency_s: elapsed,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to process audio';
      res.status(400).json({ error: message });
    }
  },
);

app.get('/api/learning/status', (_req, res) => {
  res.json(pipeline.getLearningStats());
});

app.post('/api/learning/feedback', (req, res) => {
  const userText = typeof req.body?.userText === 'string' ? req.body.userText.trim().slice(0, 1000) : '';
  const replyText = typeof req.body?.replyText === 'string' ? req.body.replyText.trim().slice(0, 2000) : undefined;
  const betterReply = typeof req.body?.betterReply === 'string' ? req.body.betterReply.trim().slice(0, 2000) : undefined;
  const intent = typeof req.body?.intent === 'string' ? req.body.intent.trim().slice(0, 40) : undefined;
  const rating = req.body?.rating === 'down' ? 'down' : 'up';

  if (!userText) {
    res.status(400).json({ error: 'userText is required for continual learning feedback' });
    return;
  }

  const outcome = pipeline.learner.applyFeedback({
    userText,
    replyText,
    betterReply,
    rating,
    intent,
  });

  res.json(outcome);
});

app.post('/api/learning/train', (req, res) => {
  const rawEpochs = Number(req.body?.epochs);
  const epochs = Number.isFinite(rawEpochs) ? Math.max(1, Math.min(5, Math.round(rawEpochs))) : 2;
  const stats = pipeline.learner.consolidateReplayEpoch(epochs);
  res.json({ stats });
});

app.post('/api/learning/reset', (_req, res) => {
  const stats = pipeline.learner.resetToBase();
  res.json({ stats });
});

app.post('/api/history/sync', (req, res) => {
  const rawTurns = Array.isArray(req.body?.turns) ? req.body.turns : [];
  const validTurns: Array<{ role: 'user' | 'assistant'; text: string }> = [];
  for (const item of rawTurns.slice(-100)) {
    if (
      item &&
      typeof item === 'object' &&
      (item.role === 'user' || item.role === 'assistant') &&
      typeof item.text === 'string' &&
      item.text.trim().length > 0
    ) {
      validTurns.push({
        role: item.role,
        text: item.text.trim().slice(0, 4000),
      });
    }
  }
  const hydrated = pipeline.hydrateHistory(validTurns);
  res.json({ hydrated });
});

app.post('/api/clear', (_req, res) => {
  pipeline.clear();
  res.json({ cleared: true });
});

app.get('/favicon.ico', (_req, res) => {
  res.status(204).end();
});

app.use(express.static(PUBLIC_DIR));

const PORT = Number(process.env.PORT || 3000);
app.listen(PORT, '0.0.0.0', () => {
  console.log(`SVA Studio running at http://0.0.0.0:${PORT}`);
});
