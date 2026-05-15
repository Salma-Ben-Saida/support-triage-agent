"""
LangGraph nodes for support triage agent.
Each node wraps existing functions for the classify -> retrieve -> respond pipeline.
Nodes: classify -> retrieve -> respond (linear graph, no branching).

Input state keys:  ticket_id, issue, subject, company, collection, llm
Output state keys: classification, retrieved_chunks, response
"""
from typing import Dict, Any
from classifier import classify
from retriever import retrieve
from responder import respond
from models import get_model, get_fallback_model
import httpx
from groq import RateLimitError

def _get_llm(state: Dict[str, Any]):
    """Get LLM from state if available, else initialize primary."""
    return state.get("llm") or get_model([])

def classify_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Classify ticket via LLM.
    Sets: classification (product_area, request_type, urgency, should_escalate)
    """
    print(f"[NODE_CLASSIFY] -> ticket_id={state.get('ticket_id')}")
    llm = _get_llm(state)
    try:
        classification = classify(llm, state["issue"], state["subject"], state["company"])
    except (RateLimitError, httpx.TimeoutException):
        print("[NODE_CLASSIFY] -> Rate limit, switching to fallback model.")
        llm = get_fallback_model([])
        state["llm"] = llm  # persist fallback for subsequent nodes
        classification = classify(llm, state["issue"], state["subject"], state["company"])
    state["classification"] = classification
    return state

def retrieve_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2: Retrieve relevant corpus chunks from ChromaDB.
    Sets: retrieved_chunks (list of text strings)
    """
    print(f"[NODE_RETRIEVE] -> ticket_id={state.get('ticket_id')}")
    query = f"{state['subject']} {state['issue']}".strip()
    chunks = retrieve(state["collection"], query, state["company"], n=3)
    state["retrieved_chunks"] = chunks
    return state

def respond_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 3: Generate grounded user-facing response.
    Sets: response (status, response, justification)
    """
    print(f"[NODE_RESPOND] -> ticket_id={state.get('ticket_id')}")
    llm = _get_llm(state)
    try:
        result = respond(
            llm,
            state["issue"],
            state["company"],
            state["retrieved_chunks"],
            state["classification"]["should_escalate"],
            state["classification"]["request_type"]  # gates invalid tickets before LLM
        )
    except (RateLimitError, httpx.TimeoutException):
        print("[NODE_RESPOND] -> Rate limit, switching to fallback model.")
        llm = get_fallback_model([])
        state["llm"] = llm
        result = respond(
            llm,
            state["issue"],
            state["company"],
            state["retrieved_chunks"],
            state["classification"]["should_escalate"],
            state["classification"]["request_type"]
        )
    state["response"] = result
    return state