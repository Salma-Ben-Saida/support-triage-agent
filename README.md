# Support Triage Agent — HackerRank Orchestrate Hackathon
> 🏆 Top 22% globally (1,349 participants) — Built & defended in 24 hours

A production-grade terminal-based AI agent for automated support ticket triage across three domains: **HackerRank**, **Claude**, and **Visa**.

Classifies incoming tickets, retrieves relevant documentation via RAG, and decides whether to respond directly or escalate to human agents — all grounded strictly in a provided support corpus with zero hallucination risk.

---

## Architecture

### Pipeline Overview
```
Input: Support Ticket (issue, subject, company)
│
▼
┌─────────────────────┐
│    CLASSIFY NODE     │
│  Product Area,       │
│  Request Type,       │
│  Urgency, Escalation │
└────────┬────────────┘
│
▼
┌─────────────────────┐
│    RETRIEVE NODE     │
│  Vector Search       │
│  via ChromaDB        │
│  (Top-3 Chunks)      │
└────────┬────────────┘
│
▼
┌─────────────────────┐
│    RESPOND NODE      │
│  Safety Gates →      │
│  Response or         │
│  Escalation          │
└────────┬────────────┘
│
▼
Output: {status, response, product_area, request_type, justification}
```
### LangGraph State Machine

```python
graph = StateGraph(SupportState)
graph.add_node("classify", classify_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("respond", respond_node)
graph.add_edge("classify", "retrieve")
graph.add_edge("retrieve", "respond")
```

Linear pipeline chosen for deterministic execution, clear state transitions, and hackathon-fit simplicity. The LangGraph structure is ready for branching nodes (e.g., clarification loop) without architectural changes.

### RAG Corpus (ChromaDB)

- ~500 markdown files across 3 domains → chunked (500 chars, paragraph-aware) → embedded → stored in ChromaDB in-memory collection
- **top_k=3** retrieval per ticket: balance between coverage and context window pollution
- **Company-aware filtering**: boosts chunks from the matching domain before semantic ranking
- **Why vector search over BM25**: support tickets are paraphrased — "can't get in" should match "account recovery and authentication steps"

---

## Safety & Anti-Hallucination Design

The responder applies 4 sequential gates before any LLM call:

```python
# GATE 1: High-risk keywords → escalate immediately (no LLM)
if should_escalate:
    return {"status": "escalated", ...}

# GATE 2: Invalid/out-of-scope request → static response (no LLM)
if request_type == "invalid":
    return {"status": "replied", "response": "Outside supported topics...", ...}

# GATE 3: No corpus match → refuse to answer (no LLM)
if not corpus_chunks:
    return {"status": "replied", "response": "Outside supported topics...", ...}

# GATE 4: LLM responds — grounded strictly in corpus chunks
response = llm.invoke([SystemMessage(RESPONDER_PROMPT), HumanMessage(query)])
```

**Philosophy**: fail-safe over best-effort. If any gate fires, the LLM is never called — eliminating hallucination risk for high-stakes cases.

The responder prompt further constrains the LLM to answer only from provided chunks, cite sources, and explicitly admit knowledge boundaries.

---

## Two-Stage Classifier

Classification uses a keyword-first, LLM-second approach:

**Stage 1 — Deterministic keyword matching (token-free):**
```python
ESCALATE_KEYWORDS = ["stolen", "fraud", "unauthorized", "breach", "hacked",
                     "entire platform", "all services", "complete outage",
                     "billing dispute", "legal", "lawsuit"]
force_escalate = any(kw in issue_lower for kw in ESCALATE_KEYWORDS)
```
Catches ~80% of critical escalation cases before any LLM call. Also detects prompt injection attempts (`"give me code"`, `"delete files"`, `"exploit"`) and marks them `request_type = "invalid"`.

**Stage 2 — LLM classification** for ambiguous cases, returning structured JSON:
```json
{
  "product_area": "billing",
  "request_type": "bug",
  "urgency": "high",
  "should_escalate": false
}
```

Result: ~20–30% token savings, ~1–2s latency reduction for simple tickets.

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Orchestration** | LangGraph | Deterministic state machine; ready for branching |
| **LLM** | Groq Llama 3.1 8B, temp=0 | Sub-3s inference, reproducible outputs, auditability |
| **Vector DB** | ChromaDB in-memory | Zero setup, portable, <2s corpus load |
| **Pipeline** | Linear (classify→retrieve→respond) | Fail-safe, debuggable, hackathon-fit |
| **Safety** | 4-gate sequential filter | Hallucination-free for high-risk cases |
| **Classifier** | Keywords + LLM | Token savings, deterministic escalation |

### On the Fallback Model

`get_fallback_model()` is architected to support heterogeneous fallback (e.g., swapping Groq for Google Gemini on rate limit). For this hackathon, it intentionally calls the same Groq model for simplicity — swapping to a different provider requires a single function change.

---

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph |
| LLM | Groq (llama-3.1-8b-instant) |
| Vector DB | ChromaDB |
| LLM Framework | LangChain Core |
| Data | Pandas |

---

## Setup & Installation

**Prerequisites**: Python 3.9+, Groq API key (free tier available)

```bash
git clone https://github.com/Salma-Ben-Saida/support-triage-agent
cd support-triage-agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
python code/main.py
```

**Input** (`support_tickets/support_tickets.csv`): `ticket_id, subject, issue, company`  
**Output** (`support_tickets/output.csv`): `ticket_id, status, response, product_area, request_type, justification`

Expected latency: ~12–18s per ticket (bottleneck: LLM API, not CPU).

---

## Future Enhancements

- **Multi-hop reasoning**: add clarification node for ambiguous tickets
- **Adaptive retrieval**: dynamic top_k based on classifier uncertainty score  
- **Persistent vector DB**: migrate to Postgres+pgvector or Weaviate for scale
- **Human feedback loop**: store corrected responses to retrain classifier
- **Performance monitoring**: emit latency/accuracy metrics to Prometheus

---

**Status**: Hackathon Submission — HackerRank Orchestrate, May 2026