# Grounded Customer Support RAG & Tool-Calling Agent

A multi-provider customer support agent grounded in Markdown policy documents (ChromaDB) with live order lookups and escalation ticket persistence (DuckDB), exposed via FastAPI and a Streamlit UI with an expandable citation and tool-call trace.

## Demo

### Chained Order Lookup, Policy Citations & Escalation Ticket (Gemini)
![Order lookup and escalation ticket creation with policy citations](demo-escalation-trace.png)

### Custom-Item Return Reasoning (Groq)
![Custom item return check showing DuckDB tool output and returns policy citation](demo-custom-return.png)

### Local Out-of-Scope Refusal Gate (0 Citations, 0 Tools)
![Out-of-scope Bitcoin refusal blocked locally with zero citations and zero tool calls](demo-refusal-gate.png)
## Architecture

1. **Knowledge Base & Retrieval (`src/ingest.py`, `src/retriever.py`)**
   - Splits 5 Markdown policy files (`data/kb/`) by `##` / `###` headings so policy rules and exceptions stay intact inside each chunk.
   - Indexes chunks into persistent ChromaDB using cosine distance (`all-MiniLM-L6-v2` ONNX embeddings) with a calibrated distance cutoff (`max_distance = 0.66`) separating in-scope queries (`<= 0.5137`) from out-of-scope queries (`>= 0.7404`).
2. **Validated Database Tools (`src/db.py`, `src/tools.py`)**
   - DuckDB backing store with `orders` and `escalation_tickets` tables.
   - Parameterized SQL queries, Pydantic input validation, and referential integrity checks prevent invalid or hallucinated `order_id` writes.
3. **Multi-Provider Agent Loop (`src/llm_client.py`, `src/agent.py`)**
   - Unified `BaseLLMClient` interface supporting **Gemini** (`google-genai`) and **Groq** (`groq`).
   - Code-enforced refusal gate when no KB chunks pass the distance cutoff and no order tool applies.
   - Tool-calling loop capped at 3 turns, with post-lookup policy enrichment after `get_order_status`.
4. **API & UI (`src/api.py`, `app.py`)**
   - FastAPI `POST /chat` returning structured JSON (`answer`, `citations`, `tools_called`, `provider`).
   - Streamlit chat frontend with provider switching and an expandable **Citations & Tool Trace** panel.

## Evaluation Results (`pytest`)

Evaluated across 18 automated test cases (`evals/cases.json`) using isolated temporary DuckDB instances per case:

| Evaluation Bucket | `gemini:gemini-3.5-flash-lite` (Pass Rate — Avg Latency) | `groq:openai/gpt-oss-120b` (Pass Rate — Avg Latency) |
| :--- | :---: | :---: |
| Retrieval Accuracy | 6/6 (100%) — 2.09s | 6/6 (100%) — 1.38s |
| Tool Calling + DB Persistence | 6/6 (100%) — 3.14s | 6/6 (100%) — 12.81s |
| Out-of-Scope Refusal | 6/6 (100%) — 0.39s | 6/6 (100%) — 0.32s |
| **Overall** | **18/18 (100%) — 1.87s** | **18/18 (100%) — 4.84s** |

### Key Takeaways
- **Local refusal gate (under 0.4s):** Out-of-scope queries are filtered at the ChromaDB cosine-distance threshold (`0.66`) with zero hallucinated numbers and zero unnecessary API or tool calls.
- **Latency tradeoff by workload:** `openai/gpt-oss-120b` on Groq edges out Gemini on single-turn RAG (`1.38s` vs `2.09s`), while `gemini-3.5-flash-lite` is 4x faster on multi-turn tool calling (`3.14s` vs `12.81s`) at identical 100% accuracy.
- **Validated DB mutations:** Both providers achieved 6/6 on tool selection, `order_id` extraction, live `escalation_tickets` inserts in DuckDB, and blocking writes for non-existent orders (`ORD-9999`).### Key Takeaways
- **Refusal gate latency (~0.38s):** Out-of-scope queries are filtered locally at the retrieval layer with zero hallucinated numbers and zero unnecessary tool calls.
- **Tool reliability (100% both providers):** Both models accurately extracted `order_id` values, verified order details before escalating, persisted valid tickets to DuckDB, and blocked ticket creation for non-existent orders (`ORD-9999`).

## Quickstart

### 1. Install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
