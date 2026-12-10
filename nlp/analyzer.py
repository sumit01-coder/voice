"""From-scratch offline English NLP engine: Intent, Sentiment, Entities, and Segmentation."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from nlp.text_normalizer import normalize_for_speech

# Curated zero-external-AI English conversational training corpus for Naive Bayes + TF-IDF
_INTENT_EXAMPLES: Dict[str, List[str]] = {
    "greeting": [
        "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
        "hello there", "hi sva", "hey assistant", "howdy", "greetings",
        "hello how are you", "hi how are you doing today",
    ],
    "farewell": [
        "bye", "goodbye", "see you later", "talk to you soon", "good night",
        "bye bye", "exit", "quit", "take care", "catch you later",
    ],
    "identity": [
        "who are you", "what is your name", "tell me your name", "what are you",
        "introduce yourself", "are you an ai", "are you sva", "what is sva",
    ],
    "time_date": [
        "what time is it", "tell me the time", "current time", "what is the date",
        "what day is today", "today's date", "what is today", "time please",
    ],
    "math": [
        "calculate 5 plus 3", "what is 12 times 4", "compute 100 divided by 5",
        "add 25 and 17", "subtract 9 from 20", "what is 2 + 2", "solve 15 * 3",
        "how much is 50 minus 18", "divide 81 by 9",
    ],
    "memory_recall": [
        "what did i just say", "repeat what i said", "what did we talk about",
        "remember my previous message", "show conversation history", "what was my last question",
    ],
    "help": [
        "help", "what can you do", "how do you work", "list your features",
        "what are your capabilities", "can you help me", "i need help",
    ],
    "gratitude": [
        "thank you", "thanks", "thanks a lot", "i appreciate it", "much obliged",
        "thank you very much", "awesome thanks",
    ],
    "feeling": [
        "how are you", "how are you doing", "how do you feel", "are you okay",
        "how is it going", "how are things",
    ],
    "story_creative": [
        "tell me a story", "write a short story", "once upon a time",
        "tell a story about a dog", "make up a story", "say something creative",
    ],
}

_POSITIVE_WORDS = {
    "good", "great", "awesome", "nice", "happy", "love", "like", "wonderful",
    "excellent", "thanks", "thank", "amazing", "fantastic", "cool", "helpful",
    "clear", "well", "glad", "best", "fine", "yes", "please",
}
_NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "hate", "broken", "buzz", "noisy", "unclear",
    "wrong", "error", "fail", "failed", "slow", "sad", "angry", "problem",
    "issue", "bug", "stuck", "garbled", "poor", "worst", "no", "not",
}
_QUESTION_STARTERS = {
    "who", "what", "when", "where", "why", "how", "is", "are", "can", "could",
    "would", "should", "do", "does", "did", "will",
}


@dataclass
class NLPAnalysis:
    raw_text: str
    normalized_text: str
    punctuated_text: str
    tokens: List[str]
    intent: str
    intent_confidence: float
    sentiment: str
    sentiment_score: float
    entities: Dict[str, List[str]] = field(default_factory=dict)
    clauses: List[str] = field(default_factory=list)


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def restore_punctuation(text: str) -> str:
    """Restore clean capitalization and terminal punctuation (useful for raw ASR text)."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    if cleaned[-1] not in ".!?":
        first = _tokenize_words(cleaned)[0] if _tokenize_words(cleaned) else ""
        cleaned += "?" if first in _QUESTION_STARTERS else "."
    return cleaned[0].upper() + cleaned[1:]


def segment_clauses(text: str, max_chars: int = 90) -> List[str]:
    """Split text into natural prosodic clauses <= max_chars for clear TTS synthesis."""
    normalized = normalize_for_speech(text)
    if not normalized:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if s.strip()]
    clauses: List[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            clauses.append(sent)
            continue
        sub_parts = [p.strip() for p in re.split(r"(?<=,)\s+|\s+(?=(?:and|but|so|because|while)\s+)", sent) if p.strip()]
        for part in sub_parts:
            while len(part) > max_chars:
                cut = part.rfind(" ", 0, max_chars)
                cut = cut if cut > 20 else max_chars
                clauses.append(part[:cut].strip())
                part = part[cut:].strip()
            if part:
                clauses.append(part)
    return clauses


def extract_entities(text: str) -> Dict[str, List[str]]:
    """Extract numbers, arithmetic expressions, time/date keywords, and proper topics."""
    entities: Dict[str, List[str]] = {}
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    if nums:
        entities["numbers"] = nums

    math_expr = re.findall(
        r"(?:\d+(?:\.\d+)?\s*(?:\+|\-|\*|/|x|plus|minus|times|divided by)\s*\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if math_expr:
        entities["math_expressions"] = [m.strip() for m in math_expr]

    time_refs = re.findall(
        r"\b(?:\d{1,2}:\d{2}(?:\s*(?:am|pm))?|today|tomorrow|yesterday|morning|afternoon|evening|night|time|date|day)\b",
        text,
        flags=re.IGNORECASE,
    )
    if time_refs:
        entities["time_refs"] = list(dict.fromkeys(t.lower() for t in time_refs))

    name_match = re.findall(r"\b(?:my name is|i am|call me)\s+([a-zA-Z]{2,20})\b", text, flags=re.IGNORECASE)
    if name_match:
        entities["person_names"] = [n.capitalize() for n in name_match]

    return entities


class _NaiveBayesTFIDFIntentClassifier:
    """Offline Multinomial Naive Bayes with unigram + bigram features."""

    def __init__(self, examples: Dict[str, List[str]]) -> None:
        self.labels = sorted(examples.keys())
        self.doc_counts: Dict[str, int] = {}
        self.token_counts: Dict[str, Counter] = defaultdict(Counter)
        self.total_tokens: Dict[str, int] = defaultdict(int)
        self.vocab: set[str] = set()
        self.total_docs = 0

        for label, texts in examples.items():
            self.doc_counts[label] = len(texts)
            self.total_docs += len(texts)
            for t in texts:
                feats = self._featurize(t)
                self.token_counts[label].update(feats)
                self.total_tokens[label] += len(feats)
                self.vocab.update(feats)

    @staticmethod
    def _featurize(text: str) -> List[str]:
        words = _tokenize_words(text)
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        return words + bigrams

    def predict(self, text: str) -> Tuple[str, float]:
        feats = self._featurize(text)
        if not feats:
            return "statement", 0.0

        v_size = max(1, len(self.vocab))
        log_scores: Dict[str, float] = {}
        for label in self.labels:
            score = math.log(self.doc_counts[label] / self.total_docs)
            denom = self.total_tokens[label] + v_size
            for f in feats:
                score += math.log((self.token_counts[label][f] + 1.0) / denom)
            log_scores[label] = score

        max_log = max(log_scores.values())
        probs = {lbl: math.exp(s - max_log) for lbl, s in log_scores.items()}
        total_p = sum(probs.values())
        best_label = max(probs, key=probs.get)
        conf = probs[best_label] / total_p if total_p > 0 else 0.0
        return best_label, round(conf, 3)


class SVANLPAnalyzer:
    """Unified offline English NLP analyzer for SVA."""

    def __init__(self) -> None:
        self._classifier = _NaiveBayesTFIDFIntentClassifier(_INTENT_EXAMPLES)

    def analyze(self, text: str) -> NLPAnalysis:
        raw = (text or "").strip()
        punctuated = restore_punctuation(raw)
        normalized = normalize_for_speech(punctuated)
        tokens = _tokenize_words(raw)
        entities = extract_entities(raw)

        # Deterministic high-precision overrides before statistical classifier
        intent, conf = self._classifier.predict(raw)
        if "math_expressions" in entities:
            intent, conf = "math", 0.98
        elif conf < 0.28:
            if tokens and tokens[0] in _QUESTION_STARTERS or raw.endswith("?"):
                intent = "question"
            else:
                intent = "statement"

        pos = sum(1 for t in tokens if t in _POSITIVE_WORDS)
        neg = sum(1 for t in tokens if t in _NEGATIVE_WORDS)
        score = round((pos - neg) / max(1, len(tokens)), 3)
        if score > 0.05:
            sentiment = "positive"
        elif score < -0.05:
            sentiment = "negative"
        elif intent in ("question", "identity", "time_date"):
            sentiment = "curious"
        else:
            sentiment = "neutral"

        clauses = segment_clauses(normalized)
        return NLPAnalysis(
            raw_text=raw,
            normalized_text=normalized,
            punctuated_text=punctuated,
            tokens=tokens,
            intent=intent,
            intent_confidence=conf,
            sentiment=sentiment,
            sentiment_score=score,
            entities=entities,
            clauses=clauses,
        )
