import fs from 'node:fs';
import path from 'node:path';

export const LEARNING_INTENTS = [
  'greeting',
  'feeling',
  'farewell',
  'gratitude',
  'identity',
  'help',
  'time_date',
  'math',
  'memory_recall',
  'fact_teaching',
  'preference',
  'question',
] as const;

export type LearningIntent = (typeof LEARNING_INTENTS)[number];

export interface LearnedFact {
  id: string;
  key: string;
  value: string;
  category: 'preference' | 'fact' | 'definition' | 'note';
  sourceText: string;
  embedding: number[];
  confidence: number;
  learnedAt: number;
  reinforcements: number;
}

export interface TaughtMemory {
  id: string;
  prompt: string;
  response: string;
  intent: LearningIntent;
  embedding: number[];
  tokens: string[];
  reinforcements: number;
  updatedAt: number;
}

export interface ReplaySample {
  text: string;
  intent: LearningIntent;
  weight: number;
  isAnchor: boolean;
  timestamp: number;
}

export interface NeuralPrediction {
  intent: LearningIntent;
  confidence: number;
  probabilities: Record<string, number>;
  embedding: number[];
}

export interface RecalledKnowledge {
  source: 'taught_memory' | 'learned_fact';
  answer: string;
  confidence: number;
  matchedKey: string;
}

export interface ContinualTurnUpdate {
  trainingSteps: number;
  currentLoss: number;
  samplesLearned: number;
  factsCount: number;
  taughtCount: number;
  learnedNewFact: LearnedFact | null;
  recalledSource: RecalledKnowledge['source'] | null;
  neuralIntent: LearningIntent;
  neuralConfidence: number;
}

export interface ContinualLearningStats {
  architecture: string;
  parameterCount: number;
  inputDim: number;
  hiddenDims: [number, number];
  outputDim: number;
  trainingSteps: number;
  epochsCompleted: number;
  samplesLearned: number;
  replayBufferSize: number;
  maxReplayBuffer: number;
  factsCount: number;
  taughtCount: number;
  currentLoss: number;
  baseAccuracy: number;
  lossHistory: number[];
  facts: Array<Pick<LearnedFact, 'id' | 'key' | 'value' | 'category' | 'learnedAt' | 'reinforcements'>>;
  taughtPairs: Array<Pick<TaughtMemory, 'id' | 'prompt' | 'response' | 'intent' | 'reinforcements' | 'updatedAt'>>;
  lastUpdatedMs: number;
  checkpointActive: boolean;
}

interface MLPWeights {
  w1: number[]; // H1 * INPUT
  b1: number[]; // H1
  w2: number[]; // H2 * H1
  b2: number[]; // H2
  w3: number[]; // OUT * H2
  b3: number[]; // OUT
}

interface SerializedCheckpoint {
  version: number;
  weights: MLPWeights;
  baseWeights: MLPWeights;
  replayBuffer: ReplaySample[];
  facts: LearnedFact[];
  taughtPairs: TaughtMemory[];
  trainingSteps: number;
  epochsCompleted: number;
  samplesLearned: number;
  currentLoss: number;
  lossHistory: number[];
  lastUpdatedMs: number;
}

const INPUT_DIM = 128;
const H1_DIM = 64;
const H2_DIM = 32;
const OUT_DIM = LEARNING_INTENTS.length; // 12
const PARAMETER_COUNT =
  INPUT_DIM * H1_DIM + H1_DIM + H1_DIM * H2_DIM + H2_DIM + H2_DIM * OUT_DIM + OUT_DIM;
const MAX_REPLAY_BUFFER = 240;
const MAX_LOSS_HISTORY = 24;
const CHECKPOINT_VERSION = 1;

const STOP_WORDS = new Set([
  'a', 'an', 'the', 'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
  'to', 'of', 'in', 'on', 'at', 'for', 'with', 'by', 'from', 'about', 'into',
  'i', 'me', 'my', 'you', 'your', 'we', 'our', 'it', 'its', 'this', 'that',
  'what', 'which', 'who', 'where', 'when', 'how', 'do', 'does', 'did', 'can',
  'could', 'would', 'should', 'tell', 'please', 'know', 'remember', 'say',
]);

const BASE_TRAINING_CORPUS: Array<{ text: string; intent: LearningIntent }> = [
  // greeting
  { text: 'hello there', intent: 'greeting' },
  { text: 'hi good morning', intent: 'greeting' },
  { text: 'hey howdy', intent: 'greeting' },
  { text: 'good afternoon', intent: 'greeting' },
  { text: 'good evening assistant', intent: 'greeting' },
  { text: 'hi sva', intent: 'greeting' },
  // feeling
  { text: 'how are you doing today', intent: 'feeling' },
  { text: 'how is it going', intent: 'feeling' },
  { text: 'how are things', intent: 'feeling' },
  { text: 'what is up', intent: 'feeling' },
  { text: 'are you doing well', intent: 'feeling' },
  { text: 'how do you feel', intent: 'feeling' },
  // farewell
  { text: 'goodbye see you later', intent: 'farewell' },
  { text: 'bye for now', intent: 'farewell' },
  { text: 'talk to you soon', intent: 'farewell' },
  { text: 'good night bye', intent: 'farewell' },
  { text: 'take care see ya', intent: 'farewell' },
  { text: 'exit stop now', intent: 'farewell' },
  // gratitude
  { text: 'thank you very much', intent: 'gratitude' },
  { text: 'thanks a lot for the help', intent: 'gratitude' },
  { text: 'i appreciate your help', intent: 'gratitude' },
  { text: 'cheers thanks', intent: 'gratitude' },
  { text: 'grateful for that answer', intent: 'gratitude' },
  { text: 'many thanks', intent: 'gratitude' },
  // identity
  { text: 'who are you', intent: 'identity' },
  { text: 'what is your name', intent: 'identity' },
  { text: 'tell me about yourself', intent: 'identity' },
  { text: 'are you an ai assistant', intent: 'identity' },
  { text: 'what are you called', intent: 'identity' },
  { text: 'introduce yourself', intent: 'identity' },
  // help
  { text: 'what can you do for me', intent: 'help' },
  { text: 'help me understand your features', intent: 'help' },
  { text: 'show me your capabilities', intent: 'help' },
  { text: 'how can you assist me', intent: 'help' },
  { text: 'what commands do you support', intent: 'help' },
  { text: 'give me some help', intent: 'help' },
  // time_date
  { text: 'what time is it right now', intent: 'time_date' },
  { text: 'tell me the current time', intent: 'time_date' },
  { text: 'what is today date', intent: 'time_date' },
  { text: 'what day of the week is it', intent: 'time_date' },
  { text: 'current clock time please', intent: 'time_date' },
  { text: 'which date is today', intent: 'time_date' },
  // math
  { text: 'calculate 15 * 3', intent: 'math' },
  { text: 'what is 25 plus 17', intent: 'math' },
  { text: 'compute 100 divided by 4', intent: 'math' },
  { text: 'solve 84 minus 19', intent: 'math' },
  { text: 'how much is 12 times 8', intent: 'math' },
  { text: 'multiply 9 by 7', intent: 'math' },
  // memory_recall
  { text: 'what did i just say', intent: 'memory_recall' },
  { text: 'repeat my previous message', intent: 'memory_recall' },
  { text: 'do you remember what i told you', intent: 'memory_recall' },
  { text: 'what was my last question', intent: 'memory_recall' },
  { text: 'recall what we talked about', intent: 'memory_recall' },
  { text: 'what did i say earlier', intent: 'memory_recall' },
  // fact_teaching
  { text: 'remember that my dog is named luna', intent: 'fact_teaching' },
  { text: 'i live in seattle washington', intent: 'fact_teaching' },
  { text: 'i work as a software engineer', intent: 'fact_teaching' },
  { text: 'my project is called aurora', intent: 'fact_teaching' },
  { text: 'note that the meeting is at 4pm', intent: 'fact_teaching' },
  { text: 'rag means retrieval augmented generation', intent: 'fact_teaching' },
  // preference
  { text: 'my favorite color is cobalt blue', intent: 'preference' },
  { text: 'my favorite drink is iced matcha', intent: 'preference' },
  { text: 'i really love jazz music', intent: 'preference' },
  { text: 'my favorite programming language is typescript', intent: 'preference' },
  { text: 'i prefer dark mode themes', intent: 'preference' },
  { text: 'i like hiking in the mountains', intent: 'preference' },
  // question
  { text: 'what is my favorite color', intent: 'question' },
  { text: 'where do i live', intent: 'question' },
  { text: 'how does machine learning work', intent: 'question' },
  { text: 'why is the sky blue', intent: 'question' },
  { text: 'explain neural networks to me', intent: 'question' },
  { text: 'what does rag mean', intent: 'question' },
];

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 0xffffffff;
  };
}

function fnv1aHash(str: string): number {
  let hash = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s+\-*/?=]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

function contentTokens(text: string): string[] {
  return tokenize(text).filter((t) => t.length > 1 && !STOP_WORDS.has(t));
}

function normalizePhrase(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function tokenSimilarity(tokensA: string[], tokensB: string[]): number {
  if (tokensA.length === 0 || tokensB.length === 0) return 0;
  const setA = new Set(tokensA);
  const setB = new Set(tokensB);
  let overlap = 0;
  for (const t of setA) {
    if (setB.has(t)) overlap += 1;
  }
  return overlap / Math.sqrt(setA.size * setB.size);
}

export function encodeTextFeatures(text: string): number[] {
  const vec = new Array<number>(INPUT_DIM).fill(0);
  const trimmed = text.trim();
  const lower = trimmed.toLowerCase();
  const tokens = tokenize(lower);

  // Word unigrams (strong weight)
  for (const tok of tokens) {
    const h = fnv1aHash(`u:${tok}`);
    const idx = h % (INPUT_DIM - 4);
    const sign = (h & 1) === 0 ? 1 : -1;
    vec[idx] += sign * 1.4;

    // Character trigrams for morphological generalization
    if (tok.length >= 3) {
      const padded = `^${tok}$`;
      for (let i = 0; i <= padded.length - 3; i += 1) {
        const tri = padded.slice(i, i + 3);
        const th = fnv1aHash(`c:${tri}`);
        const tidx = th % (INPUT_DIM - 4);
        const tsign = (th & 1) === 0 ? 1 : -1;
        vec[tidx] += tsign * 0.38;
      }
    }
  }

  // Word bigrams for phrase structure
  for (let i = 0; i < tokens.length - 1; i += 1) {
    const bg = `${tokens[i]}_${tokens[i + 1]}`;
    const h = fnv1aHash(`b:${bg}`);
    const idx = h % (INPUT_DIM - 4);
    const sign = (h & 1) === 0 ? 1 : -1;
    vec[idx] += sign * 1.25;
  }

  // Dedicated structural signals in the final 4 dimensions
  vec[INPUT_DIM - 4] = trimmed.endsWith('?') ? 1.5 : 0;
  vec[INPUT_DIM - 3] = /^(what|where|when|who|why|how|which|do|does|can|is|are)\b/i.test(lower) ? 1.3 : 0;
  vec[INPUT_DIM - 2] = /\d/.test(lower) && /[+\-*/]|plus|minus|times|divided|multiply|calculate|solve/i.test(lower) ? 1.8 : 0;
  vec[INPUT_DIM - 1] = /\b(my|favorite|prefer|love|live in|work as|work at|remember that|note that|means)\b/i.test(lower) ? 1.4 : 0;

  // L2 normalize
  let normSq = 0;
  for (let i = 0; i < INPUT_DIM; i += 1) {
    normSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(normSq);
  if (norm > 1e-8) {
    for (let i = 0; i < INPUT_DIM; i += 1) {
      vec[i] /= norm;
    }
  }
  return vec;
}

function createZeroVelocity(): MLPWeights {
  return {
    w1: new Array<number>(H1_DIM * INPUT_DIM).fill(0),
    b1: new Array<number>(H1_DIM).fill(0),
    w2: new Array<number>(H2_DIM * H1_DIM).fill(0),
    b2: new Array<number>(H2_DIM).fill(0),
    w3: new Array<number>(OUT_DIM * H2_DIM).fill(0),
    b3: new Array<number>(OUT_DIM).fill(0),
  };
}

function cloneWeights(src: MLPWeights): MLPWeights {
  return {
    w1: src.w1.slice(),
    b1: src.b1.slice(),
    w2: src.w2.slice(),
    b2: src.b2.slice(),
    w3: src.w3.slice(),
    b3: src.b3.slice(),
  };
}

function initHeWeights(seed = 20260417): MLPWeights {
  const rng = createSeededRng(seed);
  const randn = () => {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const scale1 = Math.sqrt(2 / INPUT_DIM);
  const scale2 = Math.sqrt(2 / H1_DIM);
  const scale3 = Math.sqrt(1 / H2_DIM);

  return {
    w1: Array.from({ length: H1_DIM * INPUT_DIM }, () => randn() * scale1),
    b1: new Array<number>(H1_DIM).fill(0.01),
    w2: Array.from({ length: H2_DIM * H1_DIM }, () => randn() * scale2),
    b2: new Array<number>(H2_DIM).fill(0.01),
    w3: Array.from({ length: OUT_DIM * H2_DIM }, () => randn() * scale3),
    b3: new Array<number>(OUT_DIM).fill(0),
  };
}

export function normalizeIntent(intent: string): LearningIntent {
  if ((LEARNING_INTENTS as readonly string[]).includes(intent)) {
    return intent as LearningIntent;
  }
  if (intent === 'general') return 'question';
  return 'question';
}

export class ContinualLearner {
  private weights: MLPWeights;
  private baseWeights: MLPWeights;
  private velocity: MLPWeights;
  private replayBuffer: ReplaySample[] = [];
  private facts: LearnedFact[] = [];
  private taughtPairs: TaughtMemory[] = [];
  private trainingSteps = 0;
  private epochsCompleted = 0;
  private samplesLearned = 0;
  private currentLoss = 2.48;
  private lossHistory: number[] = [];
  private lastUpdatedMs = Date.now();
  private readonly checkpointPath: string | null;
  private readonly rng = createSeededRng(9137);

  constructor(checkpointPath: string | null = path.resolve(process.cwd(), 'data', 'sva-continual-model.json')) {
    this.checkpointPath = checkpointPath;
    this.weights = initHeWeights();
    this.baseWeights = cloneWeights(this.weights);
    this.velocity = createZeroVelocity();

    if (!this.loadCheckpoint()) {
      this.initializeBaseModel();
    }
  }

  private initializeBaseModel(): void {
    this.weights = initHeWeights();
    this.velocity = createZeroVelocity();
    this.replayBuffer = BASE_TRAINING_CORPUS.map((item) => ({
      text: item.text,
      intent: item.intent,
      weight: 1.0,
      isAnchor: true,
      timestamp: Date.now(),
    }));
    this.facts = [];
    this.taughtPairs = [];
    this.trainingSteps = 0;
    this.epochsCompleted = 0;
    this.samplesLearned = 0;
    this.lossHistory = [];

    // Record untrained baseline cross-entropy loss before backpropagation
    let initialLoss = 0;
    for (const sample of this.replayBuffer) {
      const idx = LEARNING_INTENTS.indexOf(sample.intent);
      const { probs } = this.forward(encodeTextFeatures(sample.text));
      initialLoss += -Math.log(Math.max(1e-7, probs[idx]));
    }
    this.currentLoss = Number((initialLoss / this.replayBuffer.length).toFixed(4));
    this.pushLoss(this.currentLoss);

    // Pre-train neural MLP with shuffled epochs so SGD+momentum converges smoothly without class oscillation
    const pretrainEpochs = 28;
    const indices = this.replayBuffer.map((_, i) => i);
    for (let ep = 0; ep < pretrainEpochs; ep += 1) {
      for (let i = indices.length - 1; i > 0; i -= 1) {
        const j = Math.floor(this.rng() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

      const lr = 0.04 * (1 - (ep / pretrainEpochs) * 0.45);
      let epochLoss = 0;
      for (const idx of indices) {
        const sample = this.replayBuffer[idx];
        const loss = this.trainSingleStep(sample.text, sample.intent, lr, 0.0);
        epochLoss += loss;
      }
      this.epochsCompleted += 1;
      const avgLoss = epochLoss / this.replayBuffer.length;
      this.currentLoss = Number(avgLoss.toFixed(4));
      if (ep % 3 === 0 || ep === pretrainEpochs - 1) {
        this.pushLoss(this.currentLoss);
      }
    }

    // Snapshot base weights as EWC anchor to prevent catastrophic forgetting
    this.baseWeights = cloneWeights(this.weights);
    this.velocity = createZeroVelocity();
    this.lastUpdatedMs = Date.now();
    this.saveCheckpoint();
  }

  private pushLoss(loss: number): void {
    if (!Number.isFinite(loss)) return;
    this.lossHistory.push(Number(loss.toFixed(4)));
    if (this.lossHistory.length > MAX_LOSS_HISTORY) {
      this.lossHistory.splice(0, this.lossHistory.length - MAX_LOSS_HISTORY);
    }
  }

  private forward(x: number[]): {
    h1Pre: number[];
    h1: number[];
    h2Pre: number[];
    h2: number[];
    probs: number[];
    embedding: number[];
  } {
    const { w1, b1, w2, b2, w3, b3 } = this.weights;

    // Layer 1: 128 -> 64 (ReLU)
    const h1Pre = new Array<number>(H1_DIM);
    const h1 = new Array<number>(H1_DIM);
    for (let i = 0; i < H1_DIM; i += 1) {
      let sum = b1[i];
      const offset = i * INPUT_DIM;
      for (let j = 0; j < INPUT_DIM; j += 1) {
        sum += w1[offset + j] * x[j];
      }
      h1Pre[i] = sum;
      h1[i] = sum > 0 ? sum : 0;
    }

    // Layer 2: 64 -> 32 (ReLU)
    const h2Pre = new Array<number>(H2_DIM);
    const h2 = new Array<number>(H2_DIM);
    let embNormSq = 0;
    for (let i = 0; i < H2_DIM; i += 1) {
      let sum = b2[i];
      const offset = i * H1_DIM;
      for (let j = 0; j < H1_DIM; j += 1) {
        sum += w2[offset + j] * h1[j];
      }
      h2Pre[i] = sum;
      const act = sum > 0 ? sum : 0;
      h2[i] = act;
      embNormSq += act * act;
    }

    const embNorm = Math.sqrt(embNormSq) || 1;
    const embedding = h2.map((v) => v / embNorm);

    // Output Layer: 32 -> 12 (Softmax)
    const logits = new Array<number>(OUT_DIM);
    let maxLogit = -Infinity;
    for (let i = 0; i < OUT_DIM; i += 1) {
      let sum = b3[i];
      const offset = i * H2_DIM;
      for (let j = 0; j < H2_DIM; j += 1) {
        sum += w3[offset + j] * h2[j];
      }
      logits[i] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    const probs = new Array<number>(OUT_DIM);
    let sumExp = 0;
    for (let i = 0; i < OUT_DIM; i += 1) {
      const e = Math.exp(clamp(logits[i] - maxLogit, -30, 30));
      probs[i] = e;
      sumExp += e;
    }
    for (let i = 0; i < OUT_DIM; i += 1) {
      probs[i] /= sumExp || 1;
    }

    return { h1Pre, h1, h2Pre, h2, probs, embedding };
  }

  private trainSingleStep(
    text: string,
    targetIntent: LearningIntent,
    learningRate = 0.018,
    ewcLambda = 0.004,
    sampleWeight = 1.0,
  ): number {
    const targetIdx = LEARNING_INTENTS.indexOf(targetIntent);
    if (targetIdx < 0) return this.currentLoss;

    const x = encodeTextFeatures(text);
    const { h1Pre, h1, h2Pre, h2, probs } = this.forward(x);
    const targetProb = Math.max(1e-7, probs[targetIdx]);
    const loss = -Math.log(targetProb) * sampleWeight;

    // Backprop: dL / dLogits = (probs - oneHot(target)) * sampleWeight
    const dLogits = new Array<number>(OUT_DIM);
    for (let i = 0; i < OUT_DIM; i += 1) {
      dLogits[i] = clamp((probs[i] - (i === targetIdx ? 1 : 0)) * sampleWeight, -1.5, 1.5);
    }

    // Gradients for Layer 3 & dH2
    const dH2 = new Array<number>(H2_DIM).fill(0);
    const momentum = 0.55;
    const { w1, b1, w2, b2, w3, b3 } = this.weights;
    const { w1: bw1, w2: bw2, w3: bw3 } = this.baseWeights;
    const v = this.velocity;

    for (let i = 0; i < OUT_DIM; i += 1) {
      const dl = dLogits[i];
      v.b3[i] = momentum * v.b3[i] - learningRate * dl;
      b3[i] += v.b3[i];

      const offset = i * H2_DIM;
      for (let j = 0; j < H2_DIM; j += 1) {
        const wIdx = offset + j;
        dH2[j] += w3[wIdx] * dl;
        const grad = clamp(dl * h2[j] + ewcLambda * (w3[wIdx] - bw3[wIdx]), -1.5, 1.5);
        v.w3[wIdx] = momentum * v.w3[wIdx] - learningRate * grad;
        w3[wIdx] += v.w3[wIdx];
      }
    }

    // Backprop through ReLU(h2Pre) -> Layer 2 & dH1
    const dH1 = new Array<number>(H1_DIM).fill(0);
    for (let i = 0; i < H2_DIM; i += 1) {
      const dh2Act = h2Pre[i] > 0 ? clamp(dH2[i], -1.5, 1.5) : 0;
      if (dh2Act === 0) continue;

      v.b2[i] = momentum * v.b2[i] - learningRate * dh2Act;
      b2[i] += v.b2[i];

      const offset = i * H1_DIM;
      for (let j = 0; j < H1_DIM; j += 1) {
        const wIdx = offset + j;
        dH1[j] += w2[wIdx] * dh2Act;
        const grad = clamp(dh2Act * h1[j] + ewcLambda * (w2[wIdx] - bw2[wIdx]), -1.5, 1.5);
        v.w2[wIdx] = momentum * v.w2[wIdx] - learningRate * grad;
        w2[wIdx] += v.w2[wIdx];
      }
    }

    // Backprop through ReLU(h1Pre) -> Layer 1
    for (let i = 0; i < H1_DIM; i += 1) {
      const dh1Act = h1Pre[i] > 0 ? clamp(dH1[i], -1.5, 1.5) : 0;
      if (dh1Act === 0) continue;

      v.b1[i] = momentum * v.b1[i] - learningRate * dh1Act;
      b1[i] += v.b1[i];

      const offset = i * INPUT_DIM;
      for (let j = 0; j < INPUT_DIM; j += 1) {
        const xj = x[j];
        if (xj === 0 && ewcLambda === 0) continue;
        const wIdx = offset + j;
        const grad = clamp(dh1Act * xj + ewcLambda * (w1[wIdx] - bw1[wIdx]), -1.5, 1.5);
        v.w1[wIdx] = momentum * v.w1[wIdx] - learningRate * grad;
        w1[wIdx] += v.w1[wIdx];
      }
    }

    this.trainingSteps += 1;
    return loss;
  }

  predictIntent(text: string): NeuralPrediction {
    const x = encodeTextFeatures(text);
    const { probs, embedding } = this.forward(x);
    let bestIdx = 0;
    let bestProb = probs[0];
    const probabilities: Record<string, number> = {};

    for (let i = 0; i < OUT_DIM; i += 1) {
      const label = LEARNING_INTENTS[i];
      probabilities[label] = Number(probs[i].toFixed(4));
      if (probs[i] > bestProb) {
        bestProb = probs[i];
        bestIdx = i;
      }
    }

    return {
      intent: LEARNING_INTENTS[bestIdx],
      confidence: Number(bestProb.toFixed(4)),
      probabilities,
      embedding,
    };
  }

  embed(text: string): number[] {
    return this.predictIntent(text).embedding;
  }

  extractFact(userText: string): Omit<LearnedFact, 'id' | 'embedding' | 'learnedAt' | 'reinforcements'> | null {
    const clean = userText.trim().replace(/[.!]+$/, '');
    if (!clean || clean.endsWith('?') || clean.length < 6) return null;
    if (/^(what|where|when|who|why|how|which|do|does|did|can|could|is|are)\b/i.test(clean)) {
      return null;
    }

    // Pattern 1: "my favorite <attr> is <val>"
    const favMatch = clean.match(/\bmy\s+fav(?:ou?rite)?\s+([a-z][a-z\s]{1,28}?)\s+is\s+(.{1,80})$/i);
    if (favMatch) {
      const key = `favorite ${favMatch[1].trim().toLowerCase()}`;
      const value = favMatch[2].trim();
      return { key, value, category: 'preference', sourceText: clean, confidence: 0.96 };
    }

    // Pattern 2: "remember that <statement>" / "note that <statement>"
    const remMatch = clean.match(/\b(?:remember|note|keep in mind)\s+that\s+(.{4,120})$/i);
    if (remMatch) {
      const statement = remMatch[1].trim();
      // Check if inner statement has "X is Y"
      const innerEq = statement.match(/^(?:my\s+)?([a-z][a-z\s]{1,28}?)\s+is\s+(.{1,80})$/i);
      if (innerEq) {
        return {
          key: innerEq[1].trim().toLowerCase(),
          value: innerEq[2].trim(),
          category: 'note',
          sourceText: clean,
          confidence: 0.95,
        };
      }
      const keyTokens = contentTokens(statement).slice(0, 3).join(' ') || 'personal note';
      return {
        key: keyTokens,
        value: statement,
        category: 'note',
        sourceText: clean,
        confidence: 0.92,
      };
    }

    // Pattern 3: "I live in <location>" / "I'm from <location>"
    const liveMatch = clean.match(/\b(?:i\s+live\s+in|i'?m\s+based\s+in|i\s+am\s+from|i'?m\s+from)\s+([a-z0-9,\s-]{2,60})$/i);
    if (liveMatch) {
      return {
        key: 'location',
        value: liveMatch[1].trim(),
        category: 'fact',
        sourceText: clean,
        confidence: 0.94,
      };
    }

    // Pattern 4: "I work as a <role>" / "I work at <company>"
    const workAsMatch = clean.match(/\bi\s+work\s+as\s+(?:an?\s+)?([a-z0-9\s-]{2,60})$/i);
    if (workAsMatch) {
      return {
        key: 'occupation',
        value: workAsMatch[1].trim(),
        category: 'fact',
        sourceText: clean,
        confidence: 0.93,
      };
    }
    const workAtMatch = clean.match(/\bi\s+work\s+at\s+([a-z0-9\s&.-]{2,60})$/i);
    if (workAtMatch) {
      return {
        key: 'workplace',
        value: workAtMatch[1].trim(),
        category: 'fact',
        sourceText: clean,
        confidence: 0.93,
      };
    }

    // Pattern 5: "<term> means <definition>" / "<term> stands for <definition>"
    const defMatch = clean.match(/^([a-z0-9][a-z0-9\s-]{1,32}?)\s+(?:means|stands for)\s+(.{2,100})$/i);
    if (defMatch) {
      return {
        key: `definition:${defMatch[1].trim().toLowerCase()}`,
        value: defMatch[2].trim(),
        category: 'definition',
        sourceText: clean,
        confidence: 0.94,
      };
    }

    // Pattern 6: "my <attr> is <val>"
    const myAttrMatch = clean.match(/\bmy\s+([a-z][a-z\s]{1,24}?)\s+is\s+(.{1,80})$/i);
    if (myAttrMatch) {
      const key = myAttrMatch[1].trim().toLowerCase();
      const value = myAttrMatch[2].trim();
      if (!/^(question|problem|issue|answer)$/.test(key)) {
        return { key, value, category: 'fact', sourceText: clean, confidence: 0.9 };
      }
    }

    // Pattern 7: "I prefer / love / really like <val>"
    const prefMatch = clean.match(/\bi\s+(?:really\s+)?(?:love|prefer|enjoy|like)\s+(.{2,70})$/i);
    if (prefMatch) {
      const value = prefMatch[1].trim();
      if (!/^(to\s+know|you|it|that|this)$/i.test(value)) {
        return { key: 'preference', value, category: 'preference', sourceText: clean, confidence: 0.85 };
      }
    }

    return null;
  }

  private upsertFact(extracted: Omit<LearnedFact, 'id' | 'embedding' | 'learnedAt' | 'reinforcements'>): LearnedFact {
    const embedding = this.embed(`${extracted.key} ${extracted.value}`);
    const existing = this.facts.find((f) => f.key === extracted.key);
    if (existing) {
      existing.value = extracted.value;
      existing.sourceText = extracted.sourceText;
      existing.embedding = embedding;
      existing.learnedAt = Date.now();
      existing.reinforcements += 1;
      return existing;
    }

    const created: LearnedFact = {
      id: `fact_${Date.now()}_${Math.floor(this.rng() * 10000)}`,
      ...extracted,
      embedding,
      learnedAt: Date.now(),
      reinforcements: 1,
    };
    this.facts.unshift(created);
    if (this.facts.length > 80) {
      this.facts.length = 80;
    }
    return created;
  }

  recallKnowledge(queryText: string): RecalledKnowledge | null {
    const clean = queryText.trim();
    if (!clean) return null;
    const lower = clean.toLowerCase();
    const qTokens = contentTokens(clean);
    const qNorm = normalizePhrase(clean);
    const qEmbed = this.embed(clean);

    // 1. Check explicitly taught Q&A memories first (highest user authority)
    let bestTaught: { item: TaughtMemory; score: number } | null = null;
    for (const item of this.taughtPairs) {
      const itemNorm = normalizePhrase(item.prompt);
      if (itemNorm && itemNorm === qNorm) {
        return {
          source: 'taught_memory',
          answer: item.response,
          confidence: 0.99,
          matchedKey: item.prompt,
        };
      }
      const lexSim = tokenSimilarity(qTokens, item.tokens);
      const neuralSim = cosineSimilarity(qEmbed, item.embedding);
      const blended = 0.62 * lexSim + 0.38 * neuralSim;
      if (blended >= 0.64 && (!bestTaught || blended > bestTaught.score)) {
        bestTaught = { item, score: blended };
      }
    }

    if (bestTaught) {
      return {
        source: 'taught_memory',
        answer: bestTaught.item.response,
        confidence: Number(bestTaught.score.toFixed(3)),
        matchedKey: bestTaught.item.prompt,
      };
    }

    // 2. Check structured facts learned from conversations (when user is asking a question)
    const isAsking =
      clean.endsWith('?') ||
      /^(what|where|who|which|tell me|do you know|do you remember|remind me)\b/i.test(lower);
    if (!isAsking || this.facts.length === 0) return null;

    // Direct semantic shortcuts
    if (/\b(where\s+do\s+i\s+live|where\s+am\s+i\s+from|my\s+location|which\s+city)\b/i.test(lower)) {
      const loc = this.facts.find((f) => f.key === 'location');
      if (loc) {
        return {
          source: 'learned_fact',
          answer: `From our conversation, I learned that you live in ${loc.value}.`,
          confidence: 0.95,
          matchedKey: loc.key,
        };
      }
    }

    if (/\b(what\s+do\s+i\s+do\s+for\s+work|what\s+is\s+my\s+job|my\s+occupation|my\s+role)\b/i.test(lower)) {
      const occ = this.facts.find((f) => f.key === 'occupation');
      if (occ) {
        return {
          source: 'learned_fact',
          answer: `From what you shared earlier, you work as a ${occ.value}.`,
          confidence: 0.94,
          matchedKey: occ.key,
        };
      }
    }

    if (/\b(where\s+do\s+i\s+work|my\s+workplace|my\s+company)\b/i.test(lower)) {
      const wp = this.facts.find((f) => f.key === 'workplace');
      if (wp) {
        return {
          source: 'learned_fact',
          answer: `You told me earlier that you work at ${wp.value}.`,
          confidence: 0.94,
          matchedKey: wp.key,
        };
      }
    }

    const defQuery = lower.match(/\b(?:what\s+does|what\s+is)\s+([a-z0-9\s-]{2,32}?)\s+(?:mean|stand\s+for)\b/i);
    if (defQuery) {
      const term = defQuery[1].trim().toLowerCase();
      const defFact = this.facts.find((f) => f.key === `definition:${term}`);
      if (defFact) {
        return {
          source: 'learned_fact',
          answer: `You taught me that ${term} means ${defFact.value}.`,
          confidence: 0.96,
          matchedKey: defFact.key,
        };
      }
    }

    // General fact key + neural similarity matching
    let bestFact: { fact: LearnedFact; score: number } | null = null;
    for (const fact of this.facts) {
      if (fact.key === 'name') continue; // DialogueManager handles user name directly
      const cleanKey = fact.key.replace(/^definition:/, '');
      const keyTokens = contentTokens(cleanKey);

      // Exact key phrase hit in question (e.g., "what is my favorite color")
      if (cleanKey.length >= 3 && lower.includes(cleanKey)) {
        const answer =
          fact.category === 'definition'
            ? `You taught me that ${cleanKey} means ${fact.value}.`
            : fact.category === 'note'
              ? `I remembered from our conversation: ${fact.key} is ${fact.value}.`
              : `From our earlier conversation, I learned that your ${cleanKey} is ${fact.value}.`;
        return {
          source: 'learned_fact',
          answer,
          confidence: 0.95,
          matchedKey: fact.key,
        };
      }

      const lexKey = tokenSimilarity(qTokens, keyTokens);
      const neuralSim = cosineSimilarity(qEmbed, fact.embedding);
      const score = 0.65 * lexKey + 0.35 * neuralSim;
      if (lexKey >= 0.45 && score >= 0.56 && (!bestFact || score > bestFact.score)) {
        bestFact = { fact, score };
      }
    }

    if (bestFact) {
      const cleanKey = bestFact.fact.key.replace(/^definition:/, '');
      const answer =
        bestFact.fact.category === 'definition'
          ? `You taught me that ${cleanKey} means ${bestFact.fact.value}.`
          : bestFact.fact.category === 'note'
            ? `From your notes, I remember: ${bestFact.fact.value}.`
            : `From our earlier conversation, I learned that your ${cleanKey} is ${bestFact.fact.value}.`;
      return {
        source: 'learned_fact',
        answer,
        confidence: Number(bestFact.score.toFixed(3)),
        matchedKey: bestFact.fact.key,
      };
    }

    return null;
  }

  getLearnedContextSummary(limit = 6): string {
    if (this.facts.length === 0 && this.taughtPairs.length === 0) return '';
    const lines: string[] = [];
    for (const f of this.facts.slice(0, limit)) {
      lines.push(`- ${f.key}: ${f.value}`);
    }
    for (const t of this.taughtPairs.slice(0, 3)) {
      lines.push(`- When user asks "${t.prompt}", prefer answering: "${t.response}"`);
    }
    return lines.join('\n');
  }

  private addToReplayBuffer(sample: ReplaySample): void {
    // Deduplicate recent identical text
    const existingIdx = this.replayBuffer.findIndex(
      (s) => !s.isAnchor && normalizePhrase(s.text) === normalizePhrase(sample.text),
    );
    if (existingIdx >= 0) {
      this.replayBuffer[existingIdx] = sample;
      return;
    }

    this.replayBuffer.push(sample);
    if (this.replayBuffer.length > MAX_REPLAY_BUFFER) {
      const oldestNonAnchor = this.replayBuffer.findIndex((s) => !s.isAnchor);
      if (oldestNonAnchor >= 0) {
        this.replayBuffer.splice(oldestNonAnchor, 1);
      } else {
        this.replayBuffer.shift();
      }
    }
  }

  private runMiniBatchReplay(primarySample: ReplaySample, replayCount = 6, lr = 0.025): number {
    let totalLoss = this.trainSingleStep(primarySample.text, primarySample.intent, lr, 0.0025, primarySample.weight);
    let count = 1;

    if (this.replayBuffer.length > 0) {
      for (let i = 0; i < replayCount; i += 1) {
        const idx = Math.floor(this.rng() * this.replayBuffer.length);
        const replay = this.replayBuffer[idx];
        totalLoss += this.trainSingleStep(replay.text, replay.intent, lr * 0.75, 0.0025, replay.weight);
        count += 1;
      }
    }

    const avgLoss = totalLoss / count;
    this.currentLoss = Number(avgLoss.toFixed(4));
    this.pushLoss(this.currentLoss);
    this.lastUpdatedMs = Date.now();
    return this.currentLoss;
  }

  learnFromTurn(
    userText: string,
    _assistantReply: string,
    detectedIntent: string,
    recalledSource: RecalledKnowledge['source'] | null = null,
  ): ContinualTurnUpdate {
    const clean = userText.trim();
    let learnedNewFact: LearnedFact | null = null;
    let targetIntent = normalizeIntent(detectedIntent);

    // Extract structured fact/preference automatically from conversation
    const extracted = this.extractFact(clean);
    if (extracted) {
      learnedNewFact = this.upsertFact(extracted);
      targetIntent = extracted.category === 'preference' ? 'preference' : 'fact_teaching';
    }

    const sample: ReplaySample = {
      text: clean,
      intent: targetIntent,
      weight: learnedNewFact ? 1.25 : 1.0,
      isAnchor: false,
      timestamp: Date.now(),
    };

    if (clean.length >= 2) {
      this.addToReplayBuffer(sample);
      this.runMiniBatchReplay(sample, 6, 0.024);
      this.samplesLearned += 1;
      this.saveCheckpoint();
    }

    const pred = this.predictIntent(clean);
    return {
      trainingSteps: this.trainingSteps,
      currentLoss: this.currentLoss,
      samplesLearned: this.samplesLearned,
      factsCount: this.facts.length,
      taughtCount: this.taughtPairs.length,
      learnedNewFact,
      recalledSource,
      neuralIntent: pred.intent,
      neuralConfidence: pred.confidence,
    };
  }

  applyFeedback(params: {
    userText: string;
    replyText?: string;
    rating: 'up' | 'down';
    betterReply?: string;
    intent?: string;
  }): { stats: ContinualLearningStats; taught: TaughtMemory | null } {
    const prompt = params.userText.trim();
    if (!prompt) {
      return { stats: this.getStats(), taught: null };
    }

    const predicted = this.predictIntent(prompt);
    const targetIntent = params.intent ? normalizeIntent(params.intent) : predicted.intent;
    const responseToLearn = (params.betterReply?.trim() || (params.rating === 'up' ? params.replyText?.trim() : '')) || '';

    let taught: TaughtMemory | null = null;

    if (responseToLearn) {
      const normalizedPrompt = normalizePhrase(prompt);
      const existing = this.taughtPairs.find((t) => normalizePhrase(t.prompt) === normalizedPrompt);
      const embedding = this.embed(prompt);
      const tokens = contentTokens(prompt);

      if (existing) {
        existing.response = responseToLearn;
        existing.intent = targetIntent;
        existing.embedding = embedding;
        existing.tokens = tokens;
        existing.reinforcements += 1;
        existing.updatedAt = Date.now();
        taught = existing;
      } else {
        taught = {
          id: `taught_${Date.now()}_${Math.floor(this.rng() * 10000)}`,
          prompt,
          response: responseToLearn,
          intent: targetIntent,
          embedding,
          tokens,
          reinforcements: 1,
          updatedAt: Date.now(),
        };
        this.taughtPairs.unshift(taught);
        if (this.taughtPairs.length > 100) {
          this.taughtPairs.length = 100;
        }
      }
    }

    // Stronger online neural gradient update with experience replay
    const weight = params.rating === 'up' || params.betterReply ? 1.35 : 0.65;
    const sample: ReplaySample = {
      text: prompt,
      intent: targetIntent,
      weight,
      isAnchor: false,
      timestamp: Date.now(),
    };
    this.addToReplayBuffer(sample);

    const steps = params.betterReply ? 4 : 2;
    for (let s = 0; s < steps; s += 1) {
      this.runMiniBatchReplay(sample, 8, 0.026);
    }

    // Refresh embeddings of taught pairs after weight updates
    for (const item of this.taughtPairs) {
      item.embedding = this.embed(item.prompt);
    }

    this.samplesLearned += 1;
    this.saveCheckpoint();
    return { stats: this.getStats(), taught };
  }

  consolidateReplayEpoch(epochs = 2): ContinualLearningStats {
    if (this.replayBuffer.length === 0) return this.getStats();

    const indices = this.replayBuffer.map((_, i) => i);
    for (let ep = 0; ep < epochs; ep += 1) {
      for (let i = indices.length - 1; i > 0; i -= 1) {
        const j = Math.floor(this.rng() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

      let epochLoss = 0;
      for (const idx of indices) {
        const sample = this.replayBuffer[idx];
        epochLoss += this.trainSingleStep(sample.text, sample.intent, 0.014, 0.004, sample.weight);
      }
      this.epochsCompleted += 1;
      this.currentLoss = Number((epochLoss / this.replayBuffer.length).toFixed(4));
      this.pushLoss(this.currentLoss);
    }

    // Refresh neural semantic embeddings after consolidation
    for (const f of this.facts) {
      f.embedding = this.embed(`${f.key} ${f.value}`);
    }
    for (const t of this.taughtPairs) {
      t.embedding = this.embed(t.prompt);
    }

    this.lastUpdatedMs = Date.now();
    this.saveCheckpoint();
    return this.getStats();
  }

  ingestHistoricalTurns(turns: Array<{ user: string; assistant: string }>): void {
    let added = false;
    for (const turn of turns) {
      const extracted = this.extractFact(turn.user);
      if (extracted) {
        const exists = this.facts.some((f) => f.key === extracted.key && f.value === extracted.value);
        if (!exists) {
          this.upsertFact(extracted);
          added = true;
        }
      }
    }
    if (added) {
      this.lastUpdatedMs = Date.now();
      this.saveCheckpoint();
    }
  }

  evaluateBaseAccuracy(): number {
    let correct = 0;
    for (const item of BASE_TRAINING_CORPUS) {
      const pred = this.predictIntent(item.text);
      if (pred.intent === item.intent) {
        correct += 1;
      }
    }
    return Number((correct / BASE_TRAINING_CORPUS.length).toFixed(4));
  }

  resetToBase(): ContinualLearningStats {
    this.initializeBaseModel();
    return this.getStats();
  }

  getStats(): ContinualLearningStats {
    return {
      architecture: `${INPUT_DIM}→${H1_DIM}→${H2_DIM}→${OUT_DIM} Neural MLP · Replay + EWC`,
      parameterCount: PARAMETER_COUNT,
      inputDim: INPUT_DIM,
      hiddenDims: [H1_DIM, H2_DIM],
      outputDim: OUT_DIM,
      trainingSteps: this.trainingSteps,
      epochsCompleted: this.epochsCompleted,
      samplesLearned: this.samplesLearned,
      replayBufferSize: this.replayBuffer.length,
      maxReplayBuffer: MAX_REPLAY_BUFFER,
      factsCount: this.facts.length,
      taughtCount: this.taughtPairs.length,
      currentLoss: this.currentLoss,
      baseAccuracy: this.evaluateBaseAccuracy(),
      lossHistory: this.lossHistory.slice(),
      facts: this.facts.slice(0, 12).map(({ id, key, value, category, learnedAt, reinforcements }) => ({
        id,
        key,
        value,
        category,
        learnedAt,
        reinforcements,
      })),
      taughtPairs: this.taughtPairs.slice(0, 10).map(({ id, prompt, response, intent, reinforcements, updatedAt }) => ({
        id,
        prompt,
        response,
        intent,
        reinforcements,
        updatedAt,
      })),
      lastUpdatedMs: this.lastUpdatedMs,
      checkpointActive: Boolean(this.checkpointPath),
    };
  }

  saveCheckpoint(): void {
    if (!this.checkpointPath) return;
    try {
      const dir = path.dirname(this.checkpointPath);
      if (!fs.existsSync(dir)) {
        fs.mkdirSync(dir, { recursive: true });
      }
      const payload: SerializedCheckpoint = {
        version: CHECKPOINT_VERSION,
        weights: this.weights,
        baseWeights: this.baseWeights,
        replayBuffer: this.replayBuffer,
        facts: this.facts,
        taughtPairs: this.taughtPairs,
        trainingSteps: this.trainingSteps,
        epochsCompleted: this.epochsCompleted,
        samplesLearned: this.samplesLearned,
        currentLoss: this.currentLoss,
        lossHistory: this.lossHistory,
        lastUpdatedMs: this.lastUpdatedMs,
      };
      const tmpPath = `${this.checkpointPath}.tmp`;
      fs.writeFileSync(tmpPath, JSON.stringify(payload), 'utf8');
      fs.renameSync(tmpPath, this.checkpointPath);
    } catch {
      // Non-fatal in read-only or ephemeral environments
    }
  }

  private loadCheckpoint(): boolean {
    if (!this.checkpointPath) return false;
    try {
      if (!fs.existsSync(this.checkpointPath)) return false;
      const raw = fs.readFileSync(this.checkpointPath, 'utf8');
      const parsed = JSON.parse(raw) as Partial<SerializedCheckpoint>;
      if (
        parsed.version !== CHECKPOINT_VERSION ||
        !parsed.weights ||
        !parsed.baseWeights ||
        parsed.weights.w1?.length !== H1_DIM * INPUT_DIM ||
        parsed.weights.w2?.length !== H2_DIM * H1_DIM ||
        parsed.weights.w3?.length !== OUT_DIM * H2_DIM
      ) {
        return false;
      }

      this.weights = parsed.weights;
      this.baseWeights = parsed.baseWeights;
      this.velocity = createZeroVelocity();
      this.replayBuffer = Array.isArray(parsed.replayBuffer) ? parsed.replayBuffer : [];
      this.facts = Array.isArray(parsed.facts) ? parsed.facts : [];
      this.taughtPairs = Array.isArray(parsed.taughtPairs) ? parsed.taughtPairs : [];
      this.trainingSteps = Number(parsed.trainingSteps || 0);
      this.epochsCompleted = Number(parsed.epochsCompleted || 0);
      this.samplesLearned = Number(parsed.samplesLearned || 0);
      this.currentLoss = Number(parsed.currentLoss || 0.5);
      this.lossHistory = Array.isArray(parsed.lossHistory) ? parsed.lossHistory : [];
      this.lastUpdatedMs = Number(parsed.lastUpdatedMs || Date.now());
      return true;
    } catch {
      return false;
    }
  }
}
