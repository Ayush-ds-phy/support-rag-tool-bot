from pathlib import Path
import re
from typing import Any
from src.db import DEFAULT_DB_PATH
from src.ingest import DEFAULT_CHROMA_DIR
from src.llm_client import BaseLLMClient, get_llm_client
from src.retriever import DEFAULT_MAX_DISTANCE, retrieve
from src.tools import TOOL_SCHEMAS, execute_tool

MAX_TOOL_TURNS = 3

REFUSAL_MESSAGE = (
    "I cannot answer this request because it falls outside our documented support "
    "policies and available order tools. Please contact human support for assistance "
    "with topics not covered in our policy documents."
)

SYSTEM_PROMPT = """You are a grounded customer support assistant.
Follow these strict rules:
1. Answer ONLY using the Retrieved Policy Excerpts and live Tool Outputs provided in this conversation.
2. NEVER invent numbers, fees, timeframes, order details, or policies not explicitly present in the context.
3. Cite your policy sources inline using the exact bracket format [source_filename | Section], e.g. [returns_policy.md | Standard Return Window].
4. When a customer asks about a specific order (such as status, return eligibility, or escalation), call `get_order_status` first before stating order-specific facts.
5. Only call `create_escalation_ticket` when a valid order meets the escalation criteria in the policy or the customer explicitly requests escalation for an eligible issue.
6. If the retrieved excerpts and tool outputs do not cover the user's question—or if the policy explicitly marks the request out of scope—refuse clearly without guessing or inventing details."""

_ORDER_ID_PATTERN = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
_ORDER_TOOL_HINTS = (
    "order status",
    "check order",
    "my order",
    "track order",
    "track my",
    "escalation ticket",
    "create a ticket",
    "open a ticket",
    "file a ticket",
    "escalate",
)


def _needs_order_tools(message: str) -> bool:
    if _ORDER_ID_PATTERN.search(message):
        return True
    lowered = message.lower()
    return any(hint in lowered for hint in _ORDER_TOOL_HINTS)


def _clean_query_for_retrieval(message: str) -> str:
    cleaned = _ORDER_ID_PATTERN.sub("", message)
    return " ".join(cleaned.split()) or message


def _format_kb_context(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "No matching policy excerpts were retrieved for this query."
    blocks = [
        f"[{h['source']} | {h['section']}] (distance={h['distance']})\n{h['text']}"
        for h in hits
    ]
    return "\n\n---\n\n".join(blocks)


class SupportAgent:
    def __init__(
        self,
        provider: str = "gemini",
        client: BaseLLMClient | None = None,
        db_path: Path | str = DEFAULT_DB_PATH,
        chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
        max_distance: float = DEFAULT_MAX_DISTANCE,
        top_k: int = 4,
    ) -> None:
        self.client = client or get_llm_client(provider)
        self.db_path = db_path
        self.chroma_dir = chroma_dir
        self.max_distance = max_distance
        self.top_k = top_k
        self.sessions: dict[str, list[dict[str, str]]] = {}

    def run(self, message: str, session_id: str | None = None) -> dict[str, Any]:
        clean_query = _clean_query_for_retrieval(message)

        # 1. Retrieve KB context with distance threshold
        hits = retrieve(
            query=clean_query,
            k=self.top_k,
            max_distance=self.max_distance,
            chroma_dir=self.chroma_dir,
        )

        # Code-enforced refusal gate when nothing in KB matches and no order tool is needed
        if not hits and not _needs_order_tools(message):
            return {
                "answer": REFUSAL_MESSAGE,
                "citations": [],
                "tools_called": [],
                "provider": self.client.provider_name,
            }

        citations = [
            {
                "source": h["source"],
                "section": h["section"],
                "distance": h["distance"],
            }
            for h in hits
        ]
        seen_citations = {(h["source"], h["section"]) for h in hits}

        # 2. Build system prompt + retrieved KB context + recent session history
        kb_block = _format_kb_context(hits)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": f"{SYSTEM_PROMPT}\n\n## Retrieved Policy Excerpts\n{kb_block}",
            }
        ]

        if session_id and session_id in self.sessions:
            messages.extend(self.sessions[session_id][-6:])

        messages.append({"role": "user", "content": message})

        # 3. Capped tool-calling loop (max 3 tool turns)
        tools_called: list[dict[str, Any]] = []
        final_answer = ""

        for _ in range(MAX_TOOL_TURNS):
            resp = self.client.generate(messages=messages, tools=TOOL_SCHEMAS)

            if not resp.tool_calls:
                final_answer = resp.text
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.text,
                    "tool_calls": resp.tool_calls,
                    "raw_content": resp.raw_content,
                }
            )

            for tc in resp.tool_calls:
                result = execute_tool(tc.name, tc.arguments, db_path=self.db_path)
                tools_called.append(
                    {
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "result": result,
                    }
                )

                tool_payload: dict[str, Any] = dict(result)
                # After looking up an order, fetch policies tailored to the item's attributes
                if tc.name == "get_order_status" and result.get("found"):
                    item_tag = "custom personalized" if result.get("is_custom") else "standard"
                    enriched_query = (
                        f"{clean_query} {result.get('item_name', '')} "
                        f"{item_tag} {result.get('status', '')}"
                    )
                    extra_hits = retrieve(
                        query=enriched_query,
                        k=self.top_k,
                        max_distance=self.max_distance,
                        chroma_dir=self.chroma_dir,
                    )
                    new_hits = [
                        h for h in extra_hits
                        if (h["source"], h["section"]) not in seen_citations
                    ]
                    if new_hits:
                        for h in new_hits:
                            seen_citations.add((h["source"], h["section"]))
                            citations.append(
                                {
                                    "source": h["source"],
                                    "section": h["section"],
                                    "distance": h["distance"],
                                }
                            )
                        tool_payload["related_policy_excerpts"] = _format_kb_context(new_hits)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": tool_payload,
                    }
                )
        else:
            # Hit MAX_TOOL_TURNS: force a final grounded text answer without tools
            final_resp = self.client.generate(messages=messages, tools=None)
            final_answer = final_resp.text

        if not final_answer:
            final_answer = REFUSAL_MESSAGE

        if session_id:
            history = self.sessions.setdefault(session_id, [])
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": final_answer})

        return {
            "answer": final_answer,
            "citations": citations,
            "tools_called": tools_called,
            "provider": self.client.provider_name,
        }