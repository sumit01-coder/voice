/** Offline NLP-grounded Dialogue Manager and local response engine ported from SVA nlp/dialogue.py. */

import { type NLPAnalysis, SVANLPAnalyzer } from './analyzer';
import { ConversationMemory } from './memory';

export function solveSimpleMath(text: string): string | null {
  const cleaned = text
    .toLowerCase()
    .replace(/multiplied by/g, '*')
    .replace(/divided by/g, '/')
    .replace(/\bplus\b/g, '+')
    .replace(/\badd\b/g, '+')
    .replace(/\bminus\b/g, '-')
    .replace(/\bsubtract\b/g, '-')
    .replace(/\btimes\b/g, '*');

  const m = cleaned.match(/(-?\d+(?:\.\d+)?)\s*([\+\-\*\/x])\s*(-?\d+(?:\.\d+)?)/);
  if (!m) return null;

  const a = parseFloat(m[1]);
  const op = m[2] === 'x' ? '*' : m[2];
  const b = parseFloat(m[3]);
  let res: number;

  if (op === '+') {
    res = a + b;
  } else if (op === '-') {
    res = a - b;
  } else if (op === '*') {
    res = a * b;
  } else if (op === '/') {
    if (b === 0) return 'You cannot divide by zero.';
    res = a / b;
  } else {
    return null;
  }

  const val = Number.isInteger(res) ? res : Math.round(res * 10000) / 10000;
  return `The answer is ${val}.`;
}

/** Deterministic offline local conversational & story generator when neural LLM key is absent. */
export function localBrainGenerate(prompt: string, analysis: NLPAnalysis, turnCount: number): string {
  const lower = analysis.raw_text.toLowerCase();

  if (lower.includes('once upon a time')) {
    return 'Once upon a time, in a quiet sunlit valley, a curious little fox found a glowing blue lantern by the river and carried it home to share with its friends.';
  }
  if (lower.includes('happy today')) {
    return 'She was happy today because the morning air was crisp, the garden flowers had opened, and every melody on the breeze felt bright and warm.';
  }
  if (lower.includes('little bird') || lower.includes('bird flew')) {
    return 'The little bird glided over the tall pine trees and landed softly on its nest, singing a gentle tune as the golden evening settled in.';
  }
  if (lower.includes('sun was bright')) {
    return 'The sun was bright above the meadow, casting sparkling ribbons of light across the stream while children laughed along the winding wooden bridge.';
  }
  if (lower.includes('timmy') || lower.includes('small dog')) {
    return 'Timmy knelt beside the friendly small dog, offered it a fresh biscuit, and together they trotted down the lane as brand-new companions.';
  }
  if (lower.includes('joke') || lower.includes('funny')) {
    const jokes = [
      'Why do programmers prefer dark mode? Because light attracts bugs!',
      'Why did the computer go to the doctor? Because it caught a little byte of a cold!',
      'What do you call a singing laptop? A Dell!',
    ];
    return jokes[turnCount % jokes.length];
  }
  if (lower.includes('weather') || lower.includes('rain') || lower.includes('temperature')) {
    return 'I cannot check live outdoor weather while running offline, but I can still help you with time, quick math, stories, or conversation right here.';
  }
  if (lower.includes('tired') || lower.includes('sleepy') || lower.includes('exhausted')) {
    return 'It sounds like you have had a long day. Taking a short break and drinking some water can really help recharge your energy.';
  }
  if (lower.includes('sad') || lower.includes('stressed') || lower.includes('worried')) {
    return 'I am sorry you are feeling that way. Take a slow breath, and tell me what is on your mind if you want to talk it through.';
  }
  if (lower.includes('explain') || lower.includes('what is ai') || lower.includes('artificial intelligence')) {
    return 'Artificial intelligence lets software understand patterns in speech and text so it can listen, reason about what you say, and respond naturally in real time.';
  }
  if (analysis.intent === 'story_creative') {
    const stories = [
      'A small paper boat drifted down a silver creek until a gentle frog hopped aboard and steered it safely into a calm lily harbor.',
      'High above the quiet town, a clockmaker tuned a brass chime so clear that everyone paused to smile as the evening stars appeared.',
      'In a cozy library tucked beneath an oak tree, a lantern flickered to life whenever someone opened a new chapter to read aloud.',
    ];
    return stories[turnCount % stories.length];
  }

  // Remember simple "my favorite X is Y" facts cleanly
  const favMatch = analysis.raw_text.match(/\bmy favorite ([a-z ]{2,20}) is ([a-z0-9 ]{2,30})/i);
  if (favMatch) {
    return `Got it! I will remember that your favorite ${favMatch[1].trim()} is ${favMatch[2].trim()}.`;
  }

  if (analysis.sentiment === 'positive') {
    return 'That sounds wonderful! Tell me more about it, or ask me anything you would like to explore next.';
  }
  if (analysis.sentiment === 'negative') {
    return 'I hear your concern. Let us work through it together step by step—what would you like to try first?';
  }
  if (analysis.intent === 'question') {
    return `Good question! You asked: "${analysis.punctuated_text}". Right now I am running in local mode, so I can answer math, time, date, memory recall, jokes, and stories—or connect a Gemini API key in Settings for open-world answers.`;
  }

  const baseEcho = analysis.punctuated_text || prompt.split('\n').slice(-2)[0] || '';
  return `I heard you say: "${baseEcho}" I have saved it in our conversation memory. Feel free to keep speaking whenever you are ready!`;
}

function formatTime12Hour(now: Date): string {
  const hours24 = now.getHours();
  const minutes = now.getMinutes();
  const ampm = hours24 >= 12 ? 'PM' : 'AM';
  const hours12 = hours24 % 12 === 0 ? 12 : hours24 % 12;
  const minPad = String(minutes).padStart(2, '0');
  return `${hours12}:${minPad} ${ampm}`;
}

function formatDateLong(now: Date): string {
  const days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
  const months = [
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
  ];
  const dayPad = String(now.getDate()).padStart(2, '0');
  return `${days[now.getDay()]}, ${months[now.getMonth()]} ${dayPad}, ${now.getFullYear()}`;
}

export class DialogueManager {
  readonly analyzer: SVANLPAnalyzer;
  userName: string | null = null;

  constructor(analyzer?: SVANLPAnalyzer) {
    this.analyzer = analyzer ?? new SVANLPAnalyzer();
  }

  respond(
    userText: string,
    memory: ConversationMemory,
    brainGenerateFn?: (prompt: string, analysis: NLPAnalysis) => string,
    now: Date = new Date(),
  ): { reply: string; analysis: NLPAnalysis } {
    const analysis = this.analyzer.analyze(userText);
    if (analysis.entities.person_names && analysis.entities.person_names.length > 0) {
      this.userName = analysis.entities.person_names[analysis.entities.person_names.length - 1];
    }

    const intent = analysis.intent;
    let reply: string | null = null;

    if (intent === 'greeting' && analysis.intent_confidence >= 0.35) {
      const namePart = this.userName ? ` ${this.userName}` : '';
      reply = `Hello${namePart}! I am doing well. How can I help you today?`;
    } else if (intent === 'feeling' && analysis.intent_confidence >= 0.35) {
      reply = 'I am running smoothly and ready to listen and help you.';
    } else if (intent === 'farewell' && analysis.intent_confidence >= 0.35) {
      reply = 'Goodbye! Talk to you soon.';
    } else if (intent === 'gratitude' && analysis.intent_confidence >= 0.35) {
      reply = 'You are welcome! Let me know if you need anything else.';
    } else if (intent === 'identity' && analysis.intent_confidence >= 0.35) {
      reply = 'I am SVA, your English voice assistant.';
    } else if (intent === 'help' && analysis.intent_confidence >= 0.35) {
      reply = 'Just start speaking and pause when you finish. You can ask me the time, do math, tell a joke or story, or recall what we talked about.';
    } else if (intent === 'time_date' && analysis.intent_confidence >= 0.35) {
      if (analysis.tokens.includes('date') || analysis.tokens.includes('day')) {
        reply = `Today is ${formatDateLong(now)}.`;
      } else {
        reply = `The time is ${formatTime12Hour(now)}.`;
      }
    } else if (intent === 'math') {
      reply = solveSimpleMath(analysis.raw_text);
    } else if (intent === 'memory_recall' && analysis.intent_confidence >= 0.35) {
      const userTurns = memory.getTurns().filter((t) => t.role === 'user').map((t) => t.text);
      if (userTurns.length > 0) {
        const lastTurn = userTurns[userTurns.length - 1];
        const suffix = /[.!?]$/.test(lastTurn) ? '' : '.';
        reply = `You previously said: ${lastTurn}${suffix}`;
      } else {
        reply = 'We have not talked about anything earlier in this session yet.';
      }
    } else if (analysis.entities.person_names && analysis.tokens.length <= 6) {
      reply = `Nice to meet you, ${this.userName}!`;
    }

    memory.addTurn('user', analysis.punctuated_text || userText);

    if (reply === null) {
      const prompt = memory.formatContext();
      const rawBrain = brainGenerateFn
        ? brainGenerateFn(prompt, analysis)
        : localBrainGenerate(prompt, analysis, memory.length);
      reply = DialogueManager.cleanBrainReply(rawBrain, prompt);
    }

    memory.addTurn('assistant', reply);
    return { reply, analysis };
  }

  static cleanBrainReply(fullOutput: string, prompt: string): string {
    const lowerOut = fullOutput.toLowerCase();
    const marker = 'assistant:';
    let reply: string;

    if (fullOutput.startsWith(prompt)) {
      reply = fullOutput.slice(prompt.length).trim();
    } else if (lowerOut.includes(marker)) {
      const idx = lowerOut.lastIndexOf(marker) + marker.length;
      reply = fullOutput.slice(idx).trim();
    } else {
      reply = fullOutput.trim();
    }

    const lastEnd = Math.max(reply.lastIndexOf('.'), reply.lastIndexOf('!'), reply.lastIndexOf('?'));
    if (lastEnd >= 12) {
      reply = reply.slice(0, lastEnd + 1);
    }
    reply = reply.replace(/\s+/g, ' ').trim();
    return reply || 'I heard you. Tell me more.';
  }
}
