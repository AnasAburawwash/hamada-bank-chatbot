"""
app.py — Streamlit entry point for the "Hamada Bank" chatbot demo.

DISCLAIMER: Hamada Bank is a FICTIONAL, made-up bank created purely as a
running joke for this NLP course project demo. It is not a real financial
institution, is not affiliated with any real bank, and does not process
real transactions or real customer data. This is an educational parody demo.
"""

import streamlit as st
import os
import re
from datetime import datetime

from pipeline import process_message
from llm_response import generate_response_llm
from memory import ConversationMemory
from config import MEMORY_MAX_TURNS

BANK_NAME = "Hamada Bank"
ASSISTANT_NAME = "Hamada"
LOGO_PATH = os.path.join("assets", "hamada_bank_logo.png")

NON_ENGLISH_FUNNY_REPLY = (
    "\\U0001F605 Ha? I only speak English for now, ya basha (still learning other "
    "languages, I promise I'm trying my best)! Could you please ask that in English?"
)

st.set_page_config(page_title=f"{BANK_NAME} Assistant", page_icon="\U0001F3E6")

col1, col2 = st.columns([1, 4])
with col1:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=120)
with col2:
    st.title(BANK_NAME)
    st.caption(f"Virtual Assistant: {ASSISTANT_NAME} — NLP Course Final Project by Anas Aburawwash")

with st.expander("\u2139\ufe0f About this demo (please read)", expanded=False):
    st.markdown(
        f"""
        - **{BANK_NAME}** is a **completely fictional, made-up bank** created
          purely as a joke for this NLP course demo. It is NOT a real bank and
          does not handle real money, accounts, or personal data.
        - This assistant uses a **synthesized/simulated knowledge base** — all
          FAQ answers are illustrative examples, not real banking policy.
        - Currently **English only**. If you write in another language,
          {ASSISTANT_NAME} will let you know (in a friendly way!).
        - Built for a live audience demo at the Elevorix Applied AI Summit 2026.
        """
    )

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory(max_turns=MEMORY_MAX_TURNS)
if "history" not in st.session_state:
    st.session_state.history = []
    welcome = (
        f"Ahlan wa sahlan! I'm {ASSISTANT_NAME}, your virtual assistant at "
        f"{BANK_NAME}. How can I help you today?"
    )
    st.session_state.history.append(("assistant", welcome, datetime.now().strftime("%H:%M")))

for role, text, ts in st.session_state.history:
    with st.chat_message(role):
        st.write(text)
        st.caption(ts)


def is_english(text: str) -> bool:
    """
    Treat text as non-English only if a meaningful share of its actual
    letters (not punctuation, digits, or invisible control/formatting
    marks like RTL/LTR bidi markers) are non-Latin script characters.
    """
    stripped = text.strip()
    if not stripped:
        return True

    letters = [c for c in stripped if c.isalpha()]
    if not letters:
        return True

    non_latin_letters = [c for c in letters if not c.isascii()]
    ratio = len(non_latin_letters) / len(letters)

    return ratio <= 0.3


user_input = st.chat_input("Type your message...")
if user_input:
    user_ts = datetime.now().strftime("%H:%M")
    st.session_state.history.append(("user", user_input, user_ts))
    with st.chat_message("user"):
        st.write(user_input)
        st.caption(user_ts)

    if not is_english(user_input):
        response = NON_ENGLISH_FUNNY_REPLY
    else:
        with st.spinner(f"{ASSISTANT_NAME} is thinking..."):
            result = process_message(user_input, st.session_state.memory)
            response = generate_response_llm(result, st.session_state.memory)

    bot_ts = datetime.now().strftime("%H:%M")
    st.session_state.history.append(("assistant", response, bot_ts))
    with st.chat_message("assistant"):
        st.write(response)
        st.caption(bot_ts)