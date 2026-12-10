"""Offline NLP-grounded Dialogue Manager combining SVA-NLP, Memory, and SVA-Brain."""

from __future__ import annotations

import datetime
import re
from typing import Callable, Optional, Tuple

from memory.conversation import ConversationMemory
from nlp.analyzer import NLPAnalysis, SVANLPAnalyzer


def _solve_simple_math(text: str) -> Optional[str]:
    cleaned = text.lower()
    cleaned = (
        cleaned.replace("plus", "+")
        .replace("add", "+")
        .replace("minus", "-")
        .replace("subtract", "-")
        .replace("times", "*")
        .replace("multiplied by", "*")
        .replace("divided by", "/")
    )
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*([\+\-\*\/x])\s*(-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        return None
    a = float(m.group(1))
    op = "*" if m.group(2) == "x" else m.group(2)
    b = float(m.group(3))
    if op == "+":
        res = a + b
    elif op == "-":
        res = a - b
    elif op == "*":
        res = a * b
    elif op == "/":
        if b == 0:
            return "You cannot divide by zero."
        res = a / b
    else:
        return None
    val = int(res) if res.is_integer() else round(res, 4)
    return f"The answer is {val}."


class DialogueManager:
    """Routes user utterances through SVA-NLP and SVA-Brain with memory grounding."""

    def __init__(self, analyzer: Optional[SVANLPAnalyzer] = None) -> None:
        self.analyzer = analyzer if analyzer is not None else SVANLPAnalyzer()
        self.user_name: Optional[str] = None

    def respond(
        self,
        user_text: str,
        memory: ConversationMemory,
        brain_generate_fn: Callable[[str], str],
    ) -> Tuple[str, NLPAnalysis]:
        analysis = self.analyzer.analyze(user_text)
        if "person_names" in analysis.entities:
            self.user_name = analysis.entities["person_names"][-1]

        intent = analysis.intent
        reply: Optional[str] = None

        if intent == "greeting" and analysis.intent_confidence >= 0.35:
            name_part = f" {self.user_name}" if self.user_name else ""
            reply = f"Hello{name_part}! I am doing well. How can I help you today?"
        elif intent == "feeling" and analysis.intent_confidence >= 0.35:
            reply = "I am running smoothly offline and ready to help you."
        elif intent == "farewell" and analysis.intent_confidence >= 0.35:
            reply = "Goodbye! Talk to you soon."
        elif intent == "gratitude" and analysis.intent_confidence >= 0.35:
            reply = "You are welcome! Let me know if you need anything else."
        elif intent == "identity" and analysis.intent_confidence >= 0.35:
            reply = "I am SVA, your offline English voice assistant."
        elif intent == "help" and analysis.intent_confidence >= 0.35:
            reply = "You can ask me the time, do simple math, recall our chat, or ask for a short story."
        elif intent == "time_date" and analysis.intent_confidence >= 0.35:
            now = datetime.datetime.now()
            if "date" in analysis.tokens or "day" in analysis.tokens:
                reply = f"Today is {now.strftime('%A, %B %d, %Y')}."
            else:
                reply = f"The time is {now.strftime('%I:%M %p').lstrip('0')}."
        elif intent == "math":
            reply = _solve_simple_math(analysis.raw_text)
        elif intent == "memory_recall" and analysis.intent_confidence >= 0.35:
            user_turns = [t for r, t in memory.get_turns() if r == "user"]
            if user_turns:
                reply = f"You previously said: {user_turns[-1]}."
            else:
                reply = "We have not talked about anything earlier in this session yet."
        elif "person_names" in analysis.entities and len(analysis.tokens) <= 6:
            reply = f"Nice to meet you, {self.user_name}!"

        memory.add_turn("user", analysis.punctuated_text or user_text)

        if reply is None:
            prompt = memory.format_context()
            raw_brain = brain_generate_fn(prompt)
            reply = self._clean_brain_reply(raw_brain, prompt)

        memory.add_turn("assistant", reply)
        return reply, analysis

    @staticmethod
    def _clean_brain_reply(full_output: str, prompt: str) -> str:
        lower_out = full_output.lower()
        marker = "assistant:"
        if full_output.startswith(prompt):
            reply = full_output[len(prompt):].strip()
        elif marker in lower_out:
            idx = lower_out.rfind(marker) + len(marker)
            reply = full_output[idx:].strip()
        else:
            reply = full_output.strip()

        # Trim trailing incomplete fragments at the last terminal punctuation if present
        last_end = max(reply.rfind("."), reply.rfind("!"), reply.rfind("?"))
        if last_end >= 12:
            reply = reply[: last_end + 1]
        reply = re.sub(r"\s+", " ", reply).strip()
        return reply if reply else "I heard you. Tell me more."
