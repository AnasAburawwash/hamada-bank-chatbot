
"""
config.py — Centralized configuration for the Smart Customer Service Chatbot.
All secrets are read from environment variables (Streamlit secrets in production).
Never hardcode API keys here.
"""

import os

try:
    import streamlit as st
    OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", os.environ.get("OPENROUTER_API_KEY", ""))
except Exception:
    OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
    
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen/qwen3-30b-a3b-instruct-2507")
#LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen/qwen-2.5-7b-instruct")
LLM_MAX_NEW_TOKENS = 150
LLM_TEMPERATURE = 0.7
LLM_TIMEOUT_SECONDS = 30

EMOTION_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

INTENT_MODEL_PATH = os.environ.get("INTENT_MODEL_PATH", "./saved_intent_model")
COARSE_LABELS = ["billing", "complaints", "support", "returns", "general"]

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
FAQ_MATCH_THRESHOLD = 0.4

MEMORY_MAX_TURNS = 3

LOG_FILE = "conversation_log_llm.jsonl"
