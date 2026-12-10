"""In-memory conversation history management for SVA-Brain."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple


class ConversationMemory:
    """Stores recent `(role, text)` turns and formats context for `SVA-Brain`."""

    def __init__(self, max_turns: int = 20) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        self.max_turns = max_turns
        self._turns: Deque[Tuple[str, str]] = deque(maxlen=max_turns)

    def add_turn(self, role: str, text: str) -> None:
        """Append a `(role, text)` turn, evicting the oldest if at capacity."""
        self._turns.append((role.strip(), text.strip()))

    def get_turns(self) -> List[Tuple[str, str]]:
        """Return a list of stored `(role, text)` turns in chronological order."""
        return list(self._turns)

    def format_context(self) -> str:
        """Format conversation history into a prompt string for `SVA-Brain`."""
        lines = [f"{role}: {text}" for role, text in self._turns]
        lines.append("assistant:")
        return "\n".join(lines)

    def clear(self) -> None:
        """Remove all stored turns."""
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)
