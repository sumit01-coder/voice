/** Deterministic English Grapheme-to-Phoneme (G2P) converter ported from SVA nlp/phonemizer.py. */

import { normalizeForSpeech } from './textNormalizer';

export const PHONEME_VOCAB: readonly string[] = [
  '<pad>', '<unk>', '<eos>', ' ',
  '.', ',', '!', '?', '-',
  'AA', 'AE', 'AH', 'AO', 'AW', 'AY',
  'B', 'CH', 'D', 'DH', 'EH', 'ER', 'EY',
  'F', 'G', 'HH', 'IH', 'IY', 'JH', 'K',
  'L', 'M', 'N', 'NG', 'OW', 'OY',
  'P', 'R', 'S', 'SH', 'T', 'TH',
  'UH', 'UW', 'V', 'W', 'Y', 'Z', 'ZH',
];

const LEXICON: Record<string, readonly string[]> = {
  a: ['AH'], an: ['AE', 'N'], the: ['DH', 'AH'],
  i: ['AY'], "i'm": ['AY', 'M'], "i've": ['AY', 'V'], "i'll": ['AY', 'L'],
  you: ['Y', 'UW'], "you're": ['Y', 'UH', 'R'], your: ['Y', 'AO', 'R'],
  he: ['HH', 'IY'], she: ['SH', 'IY'], we: ['W', 'IY'], they: ['DH', 'EY'],
  it: ['IH', 'T'], "it's": ['IH', 'T', 'S'], is: ['IH', 'Z'], are: ['AA', 'R'],
  was: ['W', 'AA', 'Z'], were: ['W', 'ER'], be: ['B', 'IY'], been: ['B', 'IH', 'N'],
  have: ['HH', 'AE', 'V'], has: ['HH', 'AE', 'Z'], do: ['D', 'UW'], does: ['D', 'AH', 'Z'],
  hello: ['HH', 'AH', 'L', 'OW'], hi: ['HH', 'AY'], hey: ['HH', 'EY'],
  how: ['HH', 'AW'], what: ['W', 'AH', 'T'], who: ['HH', 'UW'],
  where: ['W', 'EH', 'R'], when: ['W', 'EH', 'N'], why: ['W', 'AY'],
  today: ['T', 'AH', 'D', 'EY'], good: ['G', 'UH', 'D'], morning: ['M', 'AO', 'R', 'N', 'IH', 'NG'],
  afternoon: ['AE', 'F', 'T', 'ER', 'N', 'UW', 'N'], evening: ['IY', 'V', 'N', 'IH', 'NG'],
  night: ['N', 'AY', 'T'], name: ['N', 'EY', 'M'], my: ['M', 'AY'],
  voice: ['V', 'OY', 'S'], assistant: ['AH', 'S', 'IH', 'S', 'T', 'AH', 'N', 'T'],
  sva: ['EH', 'S', 'V', 'IY', 'EY'], please: ['P', 'L', 'IY', 'Z'],
  thank: ['TH', 'AE', 'NG', 'K'], thanks: ['TH', 'AE', 'NG', 'K', 'S'],
  yes: ['Y', 'EH', 'S'], no: ['N', 'OW'], okay: ['OW', 'K', 'EY'],
  sure: ['SH', 'UH', 'R'], one: ['W', 'AH', 'N'], two: ['T', 'UW'],
  three: ['TH', 'R', 'IY'], four: ['F', 'AO', 'R'], five: ['F', 'AY', 'V'],
  six: ['S', 'IH', 'K', 'S'], seven: ['S', 'EH', 'V', 'AH', 'N'],
  eight: ['EY', 'T'], nine: ['N', 'AY', 'N'], ten: ['T', 'EH', 'N'],
  hundred: ['HH', 'AH', 'N', 'D', 'R', 'AH', 'D'], thousand: ['TH', 'AW', 'Z', 'AH', 'N', 'D'],
  there: ['DH', 'EH', 'R'], their: ['DH', 'EH', 'R'], here: ['HH', 'IH', 'R'],
  this: ['DH', 'IH', 'S'], that: ['DH', 'AE', 'T'], these: ['DH', 'IY', 'Z'],
  those: ['DH', 'OW', 'Z'], with: ['W', 'IH', 'DH'], from: ['F', 'R', 'AH', 'M'],
  for: ['F', 'AO', 'R'], of: ['AH', 'V'], to: ['T', 'UW'], and: ['AE', 'N', 'D'],
  or: ['AO', 'R'], but: ['B', 'AH', 'T'], not: ['N', 'AA', 'T'],
  can: ['K', 'AE', 'N'], "can't": ['K', 'AE', 'N', 'T'], could: ['K', 'UH', 'D'],
  would: ['W', 'UH', 'D'], should: ['SH', 'UH', 'D'], know: ['N', 'OW'],
  through: ['TH', 'R', 'UW'], though: ['DH', 'OW'], thought: ['TH', 'AO', 'T'],
  people: ['P', 'IY', 'P', 'AH', 'L'], water: ['W', 'AO', 'T', 'ER'],
  time: ['T', 'AY', 'M'], date: ['D', 'EY', 'T'], help: ['HH', 'EH', 'L', 'P'],
  offline: ['AO', 'F', 'L', 'AY', 'N'], local: ['L', 'OW', 'K', 'AH', 'L'],
  doing: ['D', 'UW', 'IH', 'NG'], well: ['W', 'EH', 'L'],
  little: ['L', 'IH', 'T', 'AH', 'L'], once: ['W', 'AH', 'N', 'S'],
  upon: ['AH', 'P', 'AA', 'N'], named: ['N', 'EY', 'M', 'D'],
};

const VOWELS = new Set(['a', 'e', 'i', 'o', 'u', 'y']);

const DIGRAPH_RULES: Array<[string, readonly string[]]> = [
  ['tion', ['SH', 'AH', 'N']],
  ['sion', ['ZH', 'AH', 'N']],
  ['igh', ['AY']],
  ['ough', ['AO']],
  ['eigh', ['EY']],
  ['tch', ['CH']],
  ['dge', ['JH']],
  ['ch', ['CH']],
  ['sh', ['SH']],
  ['th', ['TH']],
  ['ph', ['F']],
  ['wh', ['W']],
  ['ng', ['NG']],
  ['qu', ['K', 'W']],
  ['ck', ['K']],
  ['ee', ['IY']],
  ['ea', ['IY']],
  ['oo', ['UW']],
  ['ou', ['AW']],
  ['ow', ['OW']],
  ['ai', ['EY']],
  ['ay', ['EY']],
  ['oi', ['OY']],
  ['oy', ['OY']],
  ['au', ['AO']],
  ['aw', ['AO']],
  ['ar', ['AA', 'R']],
  ['er', ['ER']],
  ['ir', ['ER']],
  ['ur', ['ER']],
  ['or', ['AO', 'R']],
];

const SINGLE_CONSONANTS: Record<string, readonly string[]> = {
  b: ['B'], d: ['D'], f: ['F'], h: ['HH'], j: ['JH'],
  k: ['K'], l: ['L'], m: ['M'], n: ['N'], p: ['P'],
  r: ['R'], s: ['S'], t: ['T'], v: ['V'], w: ['W'],
  x: ['K', 'S'], z: ['Z'],
};

const SHORT_VOWELS: Record<string, readonly string[]> = {
  a: ['AE'], e: ['EH'], i: ['IH'], o: ['AA'], u: ['AH'], y: ['IY'],
};

const LONG_VOWELS: Record<string, readonly string[]> = {
  a: ['EY'], e: ['IY'], i: ['AY'], o: ['OW'], u: ['UW'], y: ['AY'],
};

export function wordToPhonemes(word: string): string[] {
  const lower = word.toLowerCase();
  const w = lower.replace(/^'+|'+$/g, '');
  if (!w) return [];
  if (LEXICON[w]) return [...LEXICON[w]];
  if (LEXICON[lower]) return [...LEXICON[lower]];

  if (lower.endsWith("'s") && word.length > 2) {
    return [...wordToPhonemes(word.slice(0, -2)), 'Z'];
  }

  const phones: string[] = [];
  let i = 0;
  const n = w.length;
  const hasSilentE =
    n >= 3 &&
    w.endsWith('e') &&
    !VOWELS.has(w[n - 2]) &&
    w.slice(0, -1).split('').some((c) => VOWELS.has(c));

  while (i < n) {
    const ch = w[i];
    if (hasSilentE && i === n - 1) break;
    if (i === 0 && n >= 3 && (w.startsWith('kn') || w.startsWith('gn') || w.startsWith('wr'))) {
      i += 1;
      continue;
    }
    if (i + 1 < n && w[i + 1] === ch && !VOWELS.has(ch)) {
      i += 1;
      continue;
    }

    let matched = false;
    for (const [pat, pOut] of DIGRAPH_RULES) {
      if (w.startsWith(pat, i)) {
        phones.push(...pOut);
        i += pat.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;

    const nxt = i + 1 < n ? w[i + 1] : '';
    if (ch === 'c') {
      phones.push(nxt === 'e' || nxt === 'i' || nxt === 'y' ? 'S' : 'K');
    } else if (ch === 'g') {
      phones.push(nxt === 'e' || nxt === 'i' || nxt === 'y' ? 'JH' : 'G');
    } else if (ch === 'y') {
      if (i === 0) {
        phones.push('Y');
      } else if (n <= 3 || (i === n - 1 && !/[aeiou]/.test(w.slice(0, -1)))) {
        phones.push('AY');
      } else {
        phones.push('IY');
      }
    } else if (SHORT_VOWELS[ch]) {
      if (hasSilentE && i === n - 3) {
        phones.push(...LONG_VOWELS[ch]);
      } else if (i === n - 1 && (ch === 'e' || ch === 'o')) {
        phones.push(...LONG_VOWELS[ch]);
      } else {
        phones.push(...SHORT_VOWELS[ch]);
      }
    } else if (SINGLE_CONSONANTS[ch]) {
      phones.push(...SINGLE_CONSONANTS[ch]);
    }
    i += 1;
  }

  return phones.length > 0 ? phones : ['AH'];
}

export function textToPhonemes(text: string, addEos = true): string[] {
  const clean = normalizeForSpeech(text).toLowerCase();
  if (!clean) return addEos ? ['<eos>'] : [];

  const tokens = clean.match(/[a-z]+(?:'[a-z]+)?|[.,!?\-]/g) ?? [];
  const seq: string[] = [];
  for (const tok of tokens) {
    if (tok === '.' || tok === ',' || tok === '!' || tok === '?' || tok === '-') {
      seq.push(tok);
    } else {
      if (seq.length > 0 && seq[seq.length - 1] !== ' ' && seq[seq.length - 1] !== '-') {
        seq.push(' ');
      }
      seq.push(...wordToPhonemes(tok));
    }
  }
  if (addEos) seq.push('<eos>');
  return seq;
}
