/** Offline English spoken-form text normalizer ported from SVA nlp/text_normalizer.py. */

const ONES = [
  'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
  'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
  'seventeen', 'eighteen', 'nineteen',
] as const;

const TENS = [
  '', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety',
] as const;

const ORDINAL_ONES: Record<number, string> = {
  1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth',
  6: 'sixth', 7: 'seventh', 8: 'eighth', 9: 'ninth', 10: 'tenth',
  11: 'eleventh', 12: 'twelfth', 13: 'thirteenth', 14: 'fourteenth',
  15: 'fifteenth', 16: 'sixteenth', 17: 'seventeenth', 18: 'eighteenth',
  19: 'nineteenth',
};

const ORDINAL_TENS: Record<number, string> = {
  20: 'twentieth', 30: 'thirtieth', 40: 'fortieth', 50: 'fiftieth',
  60: 'sixtieth', 70: 'seventieth', 80: 'eightieth', 90: 'ninetieth',
};

const ABBREVIATIONS: Array<[RegExp, string]> = [
  [/\bmr\./gi, 'mister'],
  [/\bmrs\./gi, 'missus'],
  [/\bms\./gi, 'miss'],
  [/\bdr\./gi, 'doctor'],
  [/\bprof\./gi, 'professor'],
  [/\bst\./gi, 'saint'],
  [/\bave\./gi, 'avenue'],
  [/\bvs\./gi, 'versus'],
  [/\betc\./gi, 'et cetera'],
  [/\be\.g\./gi, 'for example'],
  [/\bi\.e\./gi, 'that is'],
  [/\bno\.\s*(?=\d)/gi, 'number '],
];

export function intToWords(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  const num = Math.trunc(n);
  if (num < 0) return `minus ${intToWords(-num)}`;
  if (num < 20) return ONES[num];
  if (num < 100) {
    const t = Math.floor(num / 10);
    const r = num % 10;
    return r === 0 ? TENS[t] : `${TENS[t]} ${ONES[r]}`;
  }
  if (num < 1000) {
    const h = Math.floor(num / 100);
    const r = num % 100;
    return r === 0 ? `${ONES[h]} hundred` : `${ONES[h]} hundred ${intToWords(r)}`;
  }
  const scales: Array<[number, string]> = [
    [1_000_000_000, 'billion'],
    [1_000_000, 'million'],
    [1_000, 'thousand'],
  ];
  for (const [scale, name] of scales) {
    if (num >= scale) {
      const q = Math.floor(num / scale);
      const r = num % scale;
      const left = `${intToWords(q)} ${name}`;
      return r === 0 ? left : `${left} ${intToWords(r)}`;
    }
  }
  return String(num);
}

export function ordinalToWords(n: number): string {
  const num = Math.trunc(n);
  if (num <= 0) return intToWords(num);
  if (ORDINAL_ONES[num]) return ORDINAL_ONES[num];
  if (ORDINAL_TENS[num]) return ORDINAL_TENS[num];
  if (num < 100) {
    const t = Math.floor(num / 10);
    const r = num % 10;
    return `${TENS[t]} ${ORDINAL_ONES[r]}`;
  }
  const words = intToWords(num).split(' ');
  const last = words[words.length - 1];
  const irregular: Record<string, string> = {
    one: 'first',
    two: 'second',
    three: 'third',
    five: 'fifth',
    eight: 'eighth',
    nine: 'ninth',
    twelve: 'twelfth',
  };
  if (irregular[last]) {
    words[words.length - 1] = irregular[last];
  } else if (last.endsWith('y')) {
    words[words.length - 1] = `${last.slice(0, -1)}ieth`;
  } else {
    words[words.length - 1] = `${last}th`;
  }
  return words.join(' ');
}

function expandDecimal(numStr: string): string {
  if (!numStr.includes('.')) {
    return intToWords(parseInt(numStr, 10));
  }
  const [whole, frac] = numStr.split('.', 2);
  const wholeWords = whole ? intToWords(parseInt(whole, 10)) : 'zero';
  const fracWords = frac
    .split('')
    .filter((d) => /\d/.test(d))
    .map((d) => ONES[parseInt(d, 10)])
    .join(' ');
  return `${wholeWords} point ${fracWords}`.trim();
}

function replaceCurrency(_match: string, rawGroup: string): string {
  const raw = rawGroup.replace(/,/g, '');
  if (raw.includes('.')) {
    const [dollarsStr, centsStr] = raw.split('.', 2);
    const dollars = dollarsStr ? parseInt(dollarsStr, 10) : 0;
    const cents = parseInt((centsStr + '00').slice(0, 2), 10);
    const dUnit = dollars === 1 ? 'dollar' : 'dollars';
    if (cents === 0) return `${intToWords(dollars)} ${dUnit}`;
    const cUnit = cents === 1 ? 'cent' : 'cents';
    return `${intToWords(dollars)} ${dUnit} and ${intToWords(cents)} ${cUnit}`;
  }
  const dollars = parseInt(raw, 10);
  const dUnit = dollars === 1 ? 'dollar' : 'dollars';
  return `${intToWords(dollars)} ${dUnit}`;
}

function replaceTime(_match: string, hourStr: string, minStr: string, ampmRaw?: string): string {
  const hour = parseInt(hourStr, 10);
  const minute = parseInt(minStr, 10);
  const ampm = (ampmRaw || '').trim().toLowerCase().replace(/\./g, '');
  const hWords = intToWords(hour);
  let mWords = '';
  if (minute === 0) {
    mWords = ampm ? '' : "o'clock";
  } else if (minute < 10) {
    mWords = `oh ${intToWords(minute)}`;
  } else {
    mWords = intToWords(minute);
  }
  const suffix = ampm === 'am' ? ' a m' : ampm === 'pm' ? ' p m' : '';
  return `${hWords} ${mWords}${suffix}`.replace(/\s+/g, ' ').trim();
}

export function normalizeForSpeech(text: string): string {
  let out = (text || '').normalize('NFC');
  out = out.replace(/—/g, ', ').replace(/–/g, ', ').replace(/;/g, ',');
  out = out.replace(/[“”]/g, '"').replace(/[’‘]/g, "'");

  for (const [pattern, repl] of ABBREVIATIONS) {
    out = out.replace(pattern, repl);
  }

  out = out.replace(/\$(\d[\d,]*(?:\.\d+)?)/g, replaceCurrency);
  out = out.replace(/(\d+(?:\.\d+)?)\s*%/g, (_m, n) => `${expandDecimal(n)} percent`);
  out = out.replace(/\b(\d{1,2}):(\d{2})(?:\s*(a\.?m\.?|p\.?m\.?))?\b/gi, replaceTime);
  out = out.replace(/\b(\d+)(?:st|nd|rd|th)\b/gi, (_m, n) => ordinalToWords(parseInt(n, 10)));
  out = out.replace(/\b(\d[\d,]*\.\d+)\b/g, (_m, n) => expandDecimal(n.replace(/,/g, '')));
  out = out.replace(/\b(\d[\d,]*)\b/g, (_m, n) => intToWords(parseInt(n.replace(/,/g, ''), 10)));

  out = out
    .replace(/&/g, ' and ')
    .replace(/\+/g, ' plus ')
    .replace(/=/g, ' equals ')
    .replace(/@/g, ' at ');

  out = out.replace(/[^\w\s.,!?'\-]/g, ' ');
  out = out.replace(/\s+([.,!?])/g, '$1');
  out = out.replace(/\s+/g, ' ').trim();
  return out;
}
