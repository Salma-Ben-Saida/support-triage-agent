"""
LLM model factories. Primary: Groq Llama 3.1 8B Instant. Fallback: same for simplicity.
Deterministic: temperature=0.
"""
import os
from langchain_groq import ChatGroq
from langchain_core.language_models import BaseChatModel

def get_model(tools: list = []) -> BaseChatModel:
    """Factory: returns Groq primary (70b)."""
    print("[MODEL_INIT] -> Loading Groq (llama-3.1-8b-instant) as primary.")
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"],
        request_timeout=20  # Timeout for API calls
    ).bind_tools(tools)

def get_fallback_model(tools: list = []) -> BaseChatModel:
    """Fallback model factory. Currently same as primary for simplicity."""
    # On renvoie le même pour ne pas casser main.py
    return get_model(tools)
