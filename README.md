# Hamada Bank — Smart Customer Service Chatbot

A fictional bank chatbot demo built for an NLP course final project.
Combines emotion detection (RoBERTa), intent classification (fine-tuned
DistilBERT on Banking77), FAQ retrieval (MiniLM + RAG), conversation
memory, and a hosted LLM (via OpenRouter) for grounded response generation.

> **Disclaimer:** Hamada Bank is entirely fictional, created as a joke for
> this course project. It is not a real financial institution.

## Project structure

```
chatbot_package/
├── config.py           # Settings + secrets (env var / Streamlit secrets)
├── emotion_model.py     # RoBERTa 3-class emotion detection
├── intent_model.py      # Fine-tuned DistilBERT intent classifier
├── retriever.py         # MiniLM FAQ retrieval (RAG)
├── memory.py            # Sliding-window conversation memory
├── llm_response.py      # RAG prompt builder + hosted LLM call
├── pipeline.py           # process_message() orchestrator
├── app.py               # Streamlit chat UI
├── assets/hamada_bank_logo.png
├── saved_intent_model/  # Fine-tuned model locally
├── requirements.txt
└── .streamlit/secrets.toml.example
```

## Setup

1. Copy your fine-tuned intent model folder into `saved_intent_model/`
   
2. Rename `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
   and add your real `OPENROUTER_API_KEY`.
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run locally:
   ```
   streamlit run app.py
   ```

## Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub (`.streamlit/secrets.toml` is gitignored —
   never commit real API keys).
2. Go to share.streamlit.io, connect your GitHub repo, set main file to
   `app.py`.
3. In the app's dashboard → Settings → Secrets, paste:
   ```
   OPENROUTER_API_KEY = "sk-or-v1-your-key-here"
   ```
4. Deploy and test the live URL, including from a phone.
