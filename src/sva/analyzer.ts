/** From-scratch offline English NLP engine ported from SVA nlp/analyzer.py. */

import { normalizeForSpeech } from './textNormalizer';

export interface NLPAnalysis {
  raw_text: string;
  normalized_text: string;
  punctuated_text: string;
  tokens: string[];
  intent: string;
  intent_confidence: number;
  sentiment: 'positive' | 'negative' | 'curious' | 'neutral';
  sentiment_score: number;
  entities: Record<string, string[]>;
  clauses: string[];
}

const INTENT_EXAMPLES: Record<string, string[]> = {
  greeting: [
    'hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening',
    'hello there', 'hi sva', 'hey assistant', 'howdy', 'greetings',
    'hello how are you', 'hi how are you doing today',
  ],
  farewell: [
    'bye', 'goodbye', 'see you later', 'talk to you soon', 'good night',
    'bye bye', 'exit', 'quit', 'take care', 'catch you later',
  ],
  identity: [
    'who are you', 'what is your name', 'tell me your name', 'what are you',
    'introduce yourself', 'are you an ai', 'are you sva', 'what is sva',
  ],
  time_date: [
    'what time is it', 'tell me the time', 'current time', 'what is the date',
    'what day is today', "today's date", 'what is today', 'time please',
  ],
  math: [
    'calculate 5 plus 3', 'what is 12 times 4', 'compute 100 divided by 5',
    'add 25 and 17', 'subtract 9 from 20', 'what is 2 + 2', 'solve 15 * 3',
    'how much is 50 minus 18', 'divide 81 by 9',
  ],
  memory_recall: [
    'what did i just say', 'repeat what i said', 'what did we talk about',
    'remember my previous message', 'show conversation history', 'what was my last question',
  ],
  help: [
    'help', 'what can you do', 'how do you work', 'list your features',
    'what are your capabilities', 'can you help me', 'i need help',
  ],
  gratitude: [
    'thank you', 'thanks', 'thanks a lot', 'i appreciate it', 'much obliged',
    'thank you very much', 'awesome thanks',
  ],
  feeling: [
    'how are you', 'how are you doing', 'how do you feel', 'are you okay',
    'how is it going', 'how are things',
  ],
  story_creative: [
    'tell me a story', 'write a short story', 'once upon a time',
    'tell a story about a dog', 'make up a story', 'say something creative',
  ],
};

const POSITIVE_WORDS = new Set([
  'good', 'great', 'awesome', 'nice', 'happy', 'love', 'like', 'wonderful',
  'excellent', 'thanks', 'thank', 'amazing', 'fantastic', 'cool', 'helpful',
  'clear', 'well', 'glad', 'best', 'fine', 'yes', 'please',
]);

const NEGATIVE_WORDS = new Set([
  'bad', 'terrible', 'awful', 'hate', 'broken', 'buzz', 'noisy', 'unclear',
  'wrong', 'error', 'fail', 'failed', 'slow', 'sad', 'angry', 'problem',
  'issue', 'bug', 'stuck', 'garbled', 'poor', 'worst', 'no', 'not',
]);

const QUESTION_STARTERS = new Set([
  'who', 'what', 'when', 'where', 'why', 'how', 'is', 'are', 'can', 'could',
  'would', 'should', 'do', 'does', 'did', 'will',
]);

export function tokenizeWords(text: string): string[] {
  return (text || '').toLowerCase().match(/[a-z0-9']+/g) ?? [];
}

export function restorePunctuation(text: string): string {
  let cleaned = (text || '').trim().replace(/\s+/g, ' ');
  if (!cleaned) return '';
  if (!/[.!?]$/.test(cleaned)) {
    const words = tokenizeWords(cleaned);
    const first = words[0] ?? '';
    cleaned += QUESTION_STARTERS.has(first) ? '?' : '.';
  }
  return cleaned[0].toUpperCase() + cleaned.slice(1);
}

export function segmentClauses(text: string, maxChars = 90): string[] {
  const normalized = normalizeForSpeech(text);
  if (!normalized) return [];
  const sentences = normalized
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const clauses: string[] = [];

  for (const sent of sentences) {
    if (sent.length <= maxChars) {
      clauses.push(sent);
      continue;
    }
    const subParts = sent
      .split(/(?<=,)\s+|\s+(?=(?:and|but|so|because|while)\s+)/)
      .map((p) => p.trim())
      .filter(Boolean);
    for (let part of subParts) {
      while (part.length > maxChars) {
        let cut = part.lastIndexOf(' ', maxChars);
        if (cut <= 20) cut = maxChars;
        clauses.push(part.slice(0, cut).trim());
        part = part.slice(cut).trim();
      }
      if (part) clauses.push(part);
    }
  }
  return clauses;
}

export function extractEntities(text: string): Record<string, string[]> {
  const entities: Record<string, string[]> = {};
  const nums = text.match(/\b\d+(?:\.\d+)?\b/g);
  if (nums && nums.length > 0) {
    entities.numbers = nums;
  }

  const mathExpr = text.match(
    /(?:\d+(?:\.\d+)?\s*(?:\+|\-|\*|\/|x|plus|minus|times|divided by)\s*\d+(?:\.\d+)?)/gi,
  );
  if (mathExpr && mathExpr.length > 0) {
    entities.math_expressions = mathExpr.map((m) => m.trim());
  }

  const timeRefs = text.match(
    /\b(?:\d{1,2}:\d{2}(?:\s*(?:am|pm))?|today|tomorrow|yesterday|morning|afternoon|evening|night|time|date|day)\b/gi,
  );
  if (timeRefs && timeRefs.length > 0) {
    entities.time_refs = Array.from(new Set(timeRefs.map((t) => t.toLowerCase())));
  }

  const nameMatches: string[] = [];
  const nameRegex = /\b(?:my name is|i am|call me)\s+([a-zA-Z]{2,20})\b/gi;
  let match: RegExpExecArray | null;
  while ((match = nameRegex.exec(text)) !== null) {
    const raw = match[1];
    nameMatches.push(raw[0].toUpperCase() + raw.slice(1).toLowerCase());
  }
  if (nameMatches.length > 0) {
    entities.person_names = nameMatches;
  }

  return entities;
}

class NaiveBayesIntentClassifier {
  private labels: string[];
  private docCounts: Record<string, number> = {};
  private tokenCounts: Record<string, Map<string, number>> = {};
  private totalTokens: Record<string, number> = {};
  private vocab = new Set<string>();
  private totalDocs = 0;

  constructor(examples: Record<string, string[]>) {
    this.labels = Object.keys(examples).sort();
    for (const label of this.labels) {
      const texts = examples[label];
      this.docCounts[label] = texts.length;
      this.totalDocs += texts.length;
      const counts = new Map<string, number>();
      let total = 0;
      for (const t of texts) {
        const feats = this.featurize(t);
        for (const f of feats) {
          counts.set(f, (counts.get(f) ?? 0) + 1);
          this.vocab.add(f);
          total += 1;
        }
      }
      this.tokenCounts[label] = counts;
      this.totalTokens[label] = total;
    }
  }

  private featurize(text: string): string[] {
    const words = tokenizeWords(text);
    const bigrams: string[] = [];
    for (let i = 0; i < words.length - 1; i++) {
      bigrams.push(`${words[i]}_${words[i + 1]}`);
    }
    return [...words, ...bigrams];
  }

  predict(text: string): [string, number] {
    const feats = this.featurize(text);
    if (feats.length === 0) return ['statement', 0.0];

    const vSize = Math.max(1, this.vocab.size);
    const logScores: Record<string, number> = {};
    let maxLog = -Infinity;

    for (const label of this.labels) {
      let score = Math.log(this.docCounts[label] / this.totalDocs);
      const denom = this.totalTokens[label] + vSize;
      const counts = this.tokenCounts[label];
      for (const f of feats) {
        score += Math.log(((counts.get(f) ?? 0) + 1.0) / denom);
      }
      logScores[label] = score;
      if (score > maxLog) maxLog = score;
    }

    let totalP = 0;
    let bestLabel = this.labels[0];
    let bestP = -1;
    for (const label of this.labels) {
      const p = Math.exp(logScores[label] - maxLog);
      totalP += p;
      if (p > bestP) {
        bestP = p;
        bestLabel = label;
      }
    }
    const conf = totalP > 0 ? Math.round((bestP / totalP) * 1000) / 1000 : 0.0;
    return [bestLabel, conf];
  }
}

export class SVANLPAnalyzer {
  private classifier: NaiveBayesIntentClassifier;

  constructor() {
    this.classifier = new NaiveBayesIntentClassifier(INTENT_EXAMPLES);
  }

  analyze(text: string): NLPAnalysis {
    const raw = (text || '').trim();
    const punctuated = restorePunctuation(raw);
    const normalized = normalizeForSpeech(punctuated);
    const tokens = tokenizeWords(raw);
    const entities = extractEntities(raw);

    let [intent, conf] = this.classifier.predict(raw);
    if (entities.math_expressions) {
      intent = 'math';
      conf = 0.98;
    } else if (conf < 0.28) {
      if ((tokens.length > 0 && QUESTION_STARTERS.has(tokens[0])) || raw.endsWith('?')) {
        intent = 'question';
      } else {
        intent = 'statement';
      }
    }

    let pos = 0;
    let neg = 0;
    for (const t of tokens) {
      if (POSITIVE_WORDS.has(t)) pos += 1;
      if (NEGATIVE_WORDS.has(t)) neg += 1;
    }
    const score = Math.round(((pos - neg) / Math.max(1, tokens.length)) * 1000) / 1000;
    let sentiment: NLPAnalysis['sentiment'];
    if (score > 0.05) {
      sentiment = 'positive';
    } else if (score < -0.05) {
      sentiment = 'negative';
    } else if (intent === 'question' || intent === 'identity' || intent === 'time_date') {
      sentiment = 'curious';
    } else {
      sentiment = 'neutral';
    }

    const clauses = segmentClauses(normalized);
    return {
      raw_text: raw,
      normalized_text: normalized,
      punctuated_text: punctuated,
      tokens,
      intent,
      intent_confidence: conf,
      sentiment,
      sentiment_score: score,
      entities,
      clauses,
    };
  }
}
