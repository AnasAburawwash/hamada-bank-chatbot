"""
memory.py — Sliding-window conversation memory.
Source: notebook section 5. Keeps the last N turns for context-aware
responses and follow-up detection.
"""

from collections import deque
from config import MEMORY_MAX_TURNS


class ConversationMemory:
    """Sliding-window memory that keeps only the last `max_turns` turns."""

    def __init__(self, max_turns: int = MEMORY_MAX_TURNS):
        self.max_turns = max_turns
        self._turns = deque(maxlen=max_turns)

    def add_turn(self, user_message: str, intent: str, emotion: str, bot_response: str) -> None:
        """Append a new turn to memory, evicting the oldest if at capacity."""
        self._turns.append({
            "user_message": user_message,
            "intent": intent,
            "emotion": emotion,
            "bot_response": bot_response,
        })

    def get_context(self) -> list[dict]:
        """Return the current window of turns, oldest first."""
        return list(self._turns)

    def get_last_intent(self) -> str | None:
        """Return the intent of the most recent turn, or None if memory is empty."""
        if not self._turns:
            return None
        return self._turns[-1]["intent"]

    def __repr__(self):
        return f"ConversationMemory({len(self._turns)}/{self.max_turns} turns)"
