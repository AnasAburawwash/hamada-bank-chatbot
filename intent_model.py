"""
intent_model.py — Customer intent detection using our fine-tuned DistilBERT
model (93.11% test accuracy on Banking77, mapped to 5 coarse categories).
Source: notebook sections 3.5-3.6. Loads the SAVED model from disk — this
module never retrains, it only loads and predicts.
"""

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
import torch
import os
from config import INTENT_MODEL_PATH

_device = 0 if torch.cuda.is_available() else -1

if not os.path.exists(INTENT_MODEL_PATH):
    raise FileNotFoundError(
        f"No saved intent model found at {INTENT_MODEL_PATH}. "
        "Make sure the saved_intent_model directory is included in the deployment."
    )

_intent_model = AutoModelForSequenceClassification.from_pretrained(INTENT_MODEL_PATH)
_tokenizer = AutoTokenizer.from_pretrained(INTENT_MODEL_PATH)

_intent_pipeline = pipeline(
    "text-classification",
    model=_intent_model,
    tokenizer=_tokenizer,
    device=_device,
)


def detect_intent(text: str) -> str:
    """
    Detect customer intent using our fine-tuned DistilBERT model.

    Args:
        text (str): The customer's message.

    Returns:
        str: One of "billing", "complaints", "support", "returns", "general".
    """
    result = _intent_pipeline(text)[0]
    return result["label"]
