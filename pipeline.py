"""
pipeline.py — Orchestrates the full message-processing pipeline.
Source: notebook section 6.1. For every incoming message, runs intent
detection, emotion detection, and FAQ retrieval, combined with recent
conversation context.
"""

from intent_model import detect_intent
from emotion_model import detect_emotion
from retriever import retrieve_faq_with_threshold
from memory import ConversationMemory
from config import FAQ_MATCH_THRESHOLD


def process_message(user_text: str, memory: ConversationMemory) -> dict:
    """
    Run the full pipeline on a single user message: intent detection,
    emotion detection, and FAQ retrieval, combined with recent context.

    Args:
        user_text (str): The customer's message.
        memory (ConversationMemory): The sliding-window conversation memory.

    Returns:
        dict: intent, emotion, retrieved FAQ (or None), and context used.
    """
    intent = detect_intent(user_text)
    emotion = detect_emotion(user_text)
    faq_match = retrieve_faq_with_threshold(user_text, threshold=FAQ_MATCH_THRESHOLD)

    context = memory.get_context()

    return {
        "user_text": user_text,
        "intent": intent,
        "emotion": emotion,
        "faq_match": faq_match,
        "context": context,
    }
