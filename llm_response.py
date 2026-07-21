"""
llm_response.py — LLM-based response generation grounded in retrieved FAQ
knowledge (RAG) and conversation memory.
Source: notebook section 6.2.2. Originally ran Qwen2.5-7B-Instruct locally
(4-bit quantized via BitsAndBytesConfig). For production, the LLM call is
swapped to a hosted OpenRouter API — build_rag_prompt() and
generate_response_llm() are otherwise UNCHANGED, since they only produce
plain strings/dicts and never touch torch/CUDA directly.
"""

import requests
from config import (
    OPENROUTER_API_KEY,
    LLM_MODEL_NAME,
    LLM_MAX_NEW_TOKENS,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
)
from memory import ConversationMemory


def ask_llm(prompt: str, max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:
    """
    Sends a single prompt to the hosted LLM (via OpenRouter) and returns its
    generated text.

    Args:
        prompt (str): The instruction/question to send.
        max_new_tokens (int): Maximum length of the generated response.

    Returns:
        str: The model's response text.
    """
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
        json={
            "model": LLM_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": LLM_TEMPERATURE,
        },
        timeout=LLM_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def build_rag_prompt(user_text: str, faq_match: dict | None, emotion: str, memory: ConversationMemory) -> str:
    """
    Build the grounded RAG prompt combining conversation history, retrieved
    FAQ knowledge, the current message, and the current detected emotion.
    """
    context = memory.get_context()
    history_lines = []
    for turn in context:
        history_lines.append(f"Customer: {turn['user_message']}")
        history_lines.append(f"Agent: {turn['bot_response']}")
    history_text = "\n".join(history_lines) if history_lines else "(no prior messages)"

    if faq_match is not None:
        knowledge = f"Q: {faq_match['q']}\nA: {faq_match['a']}"
    else:
        knowledge = (
    "NO MATCHING FAQ ENTRY WAS FOUND for this question. You do NOT have "
    "any verified information to answer it. You MUST NOT use your own "
    "general knowledge about banks, apps, or payment systems. Politely "
    "tell the customer you don't have that information on file and offer "
    "to connect them with a human agent."
    )

    prompt = f"""You are a customer support agent for a banking app. Use ONLY the
knowledge below to answer — do not invent facts, steps, or details not
explicitly present in it, even if they seem like reasonable general advice.

Recent conversation (for context only — do NOT react to emotions or
issues from these past messages unless the customer repeats them now):
{history_text}

Relevant knowledge:
{knowledge}

Customer's CURRENT message: "{user_text}"
Customer's CURRENT detected emotion: {emotion}

Instructions:
- Base your tone ONLY on the customer's CURRENT message and CURRENT emotion above.
- If the current message is neutral or unrelated to prior frustration, respond
  plainly and do NOT apologize or reference earlier frustration.
- If the customer indicates a previous solution didn't work, acknowledge that
  and offer to escalate to a human agent — do NOT invent new troubleshooting
  steps that aren't in the knowledge above.
- Keep the response short (1-3 sentences), natural, and conversational.
- Do not repeat the FAQ question, just give a helpful, rephrased answer.
- If no matching FAQ was found, ask the customer to rephrase or offer a human agent.

Response:"""

    return prompt


def generate_response_llm(result: dict, memory: ConversationMemory) -> str:
    """
    Generate a natural, context-aware response using the hosted LLM, grounded
    in retrieved FAQ knowledge and recent conversation memory.

    Args:
        result (dict): Output from process_message().
        memory (ConversationMemory): Sliding window of recent turns.

    Returns:
        str: The LLM-generated response.
    """
    prompt = build_rag_prompt(
        user_text=result["user_text"],
        faq_match=result["faq_match"],
        emotion=result["emotion"],
        memory=memory,
    )

    response = ask_llm(prompt)

    memory.add_turn(
        user_message=result["user_text"],
        intent=result["intent"],
        emotion=result["emotion"],
        bot_response=response,
    )

    return response
