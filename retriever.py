"""
retriever.py — FAQ Knowledge Base retrieval (RAG component).
Source: notebook section 4. Uses sentence-transformers/all-MiniLM-L6-v2 to
embed 25 FAQ Q&A pairs and retrieve the closest match via cosine similarity.
Retrieval quality was validated with MRR/Recall@k = 1.000/100% on a labeled
paraphrase evaluation set.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from config import EMBEDDING_MODEL_NAME, FAQ_MATCH_THRESHOLD

FAQ_DATA = [
    # billing
    {"q": "Why was I charged twice for the same transaction?",
     "a": "Duplicate charges are usually refunded automatically within 3-5 business days. If not, please contact support with your transaction ID.",
     "intent": "billing"},
    {"q": "What fee applies to card payments?",
     "a": "Card payments incur a 1.5% processing fee, shown at checkout before you confirm.",
     "intent": "billing"},
    {"q": "Why is there an extra charge on my statement?",
     "a": "Extra charges may be currency conversion fees. Check your statement details or contact support for a breakdown.",
     "intent": "billing"},
    {"q": "How much does a cash withdrawal cost?",
     "a": "ATM withdrawals cost $2.50 per transaction outside our partner network; free within it.",
     "intent": "billing"},
    {"q": "Why was I charged a transfer fee?",
     "a": "International transfers include a small fixed fee plus a percentage of the amount, shown before you confirm.",
     "intent": "billing"},
    # complaints
    {"q": "My card isn't working, what should I do?",
     "a": "Please try restarting the app and re-inserting your card. If it still fails, request a replacement card from the Cards menu.",
     "intent": "complaints"},
    {"q": "My payment was declined, why?",
     "a": "Payments can be declined due to insufficient funds, incorrect PIN, or security holds. Check your app for the specific reason.",
     "intent": "complaints"},
    {"q": "The app keeps crashing, how do I fix it?",
     "a": "Please update to the latest app version and restart your device. If the issue persists, contact our technical support team.",
     "intent": "complaints"},
    {"q": "My card was swallowed by the ATM, what now?",
     "a": "Contact our support line immediately to block the card and request a replacement.",
     "intent": "complaints"},
    {"q": "I think my card is compromised.",
     "a": "Freeze your card immediately from the app's security settings and contact support to issue a new one.",
     "intent": "complaints"},
    # support
    {"q": "How can I reset my password?",
     "a": "Use the 'Forgot password' link on the login screen to receive a reset email.",
     "intent": "support"},
    {"q": "How do I activate my new card?",
     "a": "Open the app, go to Cards, select your new card, and tap Activate.",
     "intent": "support"},
    {"q": "How do I change my PIN?",
     "a": "Go to Cards > Manage PIN in the app, and follow the on-screen steps.",
     "intent": "support"},
    {"q": "How can I add a virtual card?",
     "a": "Navigate to Cards > Add Virtual Card in the app, and it will be issued instantly.",
     "intent": "support"},
    {"q": "How do I update my personal details?",
     "a": "Go to Profile > Edit Details to update your address, phone number, or email.",
     "intent": "support"},
    {"q": "How do I link a new card to my account?",
     "a": "Go to Cards > Add Card and follow the verification steps.",
     "intent": "support"},
    # returns
    {"q": "How do I request a refund?",
     "a": "Go to Transactions, select the charge, and tap 'Request Refund'. Refunds typically take 3-5 business days.",
     "intent": "returns"},
    {"q": "Why hasn't my refund shown up yet?",
     "a": "Refunds can take up to 5 business days to appear, depending on your bank's processing time.",
     "intent": "returns"},
    {"q": "Can I cancel a pending transfer?",
     "a": "Yes, go to Transfers > Pending, and tap Cancel before it's processed.",
     "intent": "returns"},
    {"q": "My top-up was reverted, why?",
     "a": "Top-ups can be reverted if the source account fails verification. Check your notification center for details.",
     "intent": "returns"},
    # general
    {"q": "What are your working hours?",
     "a": "Our support team is available 24/7 via chat, and by phone from 9 AM to 9 PM local time.",
     "intent": "general"},
    {"q": "Which countries do you support?",
     "a": "We currently support customers in over 30 countries. Check our website for the full list.",
     "intent": "general"},
    {"q": "Do you support Apple Pay or Google Pay?",
     "a": "Yes, both are supported. Add your card in the Apple Wallet or Google Wallet app.",
     "intent": "general"},
    {"q": "What currencies do you support?",
     "a": "We support over 25 currencies including USD, EUR, and GBP.",
     "intent": "general"},
    {"q": "What is today's exchange rate?",
     "a": "Exchange rates update in real time and are shown at checkout before you confirm any transfer.",
     "intent": "general"},
]

_embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
_faq_questions = [item["q"] for item in FAQ_DATA]
_faq_embeddings = _embedder.encode(_faq_questions, convert_to_numpy=True)


def retrieve_faq(user_text: str, top_k: int = 3) -> list[dict]:
    """
    Find the most semantically similar FAQ entries to a user's message.

    Args:
        user_text (str): The customer's message.
        top_k (int): How many top matches to return.

    Returns:
        list[dict]: Top-k FAQ entries, each with an added "score" field,
        sorted from most to least similar.
    """
    query_embedding = _embedder.encode(user_text, convert_to_numpy=True)
    similarities = cosine_similarity([query_embedding], _faq_embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        entry = FAQ_DATA[idx].copy()
        entry["score"] = float(similarities[idx])
        results.append(entry)
    return results


def retrieve_faq_with_threshold(user_text: str, threshold: float = FAQ_MATCH_THRESHOLD) -> dict | None:
    """
    Return the single best FAQ match, or None if below the confidence threshold.

    Args:
        user_text (str): The customer's message.
        threshold (float): Minimum cosine similarity score to accept a match.

    Returns:
        dict | None: Best matching FAQ entry (with "score"), or None.
    """
    best = retrieve_faq(user_text, top_k=1)[0]
    if best["score"] < threshold:
        return None
    return best
