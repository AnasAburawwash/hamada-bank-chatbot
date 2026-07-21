"""
emotion_model.py — Emotion detection using RoBERTa 3-class sentiment model.
Source: notebook section 2.2. cardiffnlp/twitter-roberta-base-sentiment-latest
was chosen over DistilBERT-SST2 (section 2.1) because it has a native neutral
class, avoiding false "angry" labels on calm, factual requests.
"""

from transformers import pipeline
import torch
from config import EMOTION_MODEL_NAME

_device = 0 if torch.cuda.is_available() else -1

_sentiment_model = pipeline(
    "sentiment-analysis",
    model=EMOTION_MODEL_NAME,
    device=_device,
)


def detect_emotion(text: str) -> str:
    """
    Detect customer emotion using a 3-class sentiment model (RoBERTa fine-tuned
    on tweets). Natively outputs negative/neutral/positive labels, avoiding the
    false "angry" classifications seen with 2-class sentiment models.

    Args:
        text (str): The customer's message.

    Returns:
        str: One of "angry", "happy", or "neutral".
    """
    result = _sentiment_model(text)[0]
    label = result["label"].lower()

    if label == "negative":
        return "angry"
    elif label == "positive":
        return "happy"
    else:
        return "neutral"
