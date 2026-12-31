import os
from pathlib import Path
import uuid
import httpx
import streamlit as st
from src.agent import SupportAgent
from src.db import DEFAULT_DB_PATH, init_schema, seed_orders
from src.ingest import DEFAULT_CHROMA_DIR, ingest_kb

# Load Streamlit Cloud secrets into env vars (silently skipped locally if no secrets.toml)
try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:
    pass

API_URL = os.getenv("API_URL", "").strip()

st.set_page_config(page_title="Support RAG + Tool Bot", layout="centered")
st.title("Grounded Support Agent")
st.caption("RAG over Markdown policies (ChromaDB) + live order tools (DuckDB)")


@st.cache_resource(show_spinner="Initializing knowledge base and order database...")
def init_local_agents() -> dict[str, SupportAgent]:
    if not Path(DEFAULT_DB_PATH).exists():
        init_schema(DEFAULT_DB_PATH)
        seed_orders(DEFAULT_DB_PATH)
    ingest_kb(chroma_dir=DEFAULT_CHROMA_DIR)
    return {}


def run_agent(prompt: str, session_id: str, provider: str) -> dict:
    if API_URL:
        resp = httpx.post(
            API_URL,
            json={"message": prompt, "session_id": session_id, "provider": provider},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()

    agents = init_local_agents()
    if provider not in agents:
        agents[provider] = SupportAgent(provider=provider)
    return agents[provider].run(message=prompt, session_id=session_id)


if "session_id" not in st.session_state:
    st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("LLM Provider", ["gemini", "groq"], index=0)
    st.text_input("Session ID", value=st.session_state.session_id, disabled=True)

    if st.button("New Chat", use_container_width=True):
        st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Sample Seeded Orders**")
    st.markdown(
        "- `ORD-1001` — Standard keyboard (delivered)\n"
        "- `ORD-1002` — Custom desk mat (non-returnable)\n"
        "- `ORD-1003` — Headphones, $249.99 (delayed)\n"
        "- `ORD-1004` — USB-C dock (in transit)\n"
        "- `ORD-1005` — 4K webcam (past 30-day window)"
    )


def render_trace(citations: list, tools_called: list, provider_name: str) -> None:
    label = (
        f"Citations ({len(citations)}) & Tool Trace ({len(tools_called)}) "
        f"— {provider_name}"
    )
    with st.expander(label, expanded=False):
        st.markdown("**Retrieved Policy Citations**")
        if citations:
            for c in citations:
                st.markdown(
                    f"- `{c['source']}` | **{c['section']}** "
                    f"(cosine distance: `{c['distance']}`)"
                )
        else:
            st.caption("None — no policy chunks passed the distance threshold.")

        st.markdown("**Live DuckDB Tool Calls**")
        if tools_called:
            for idx, tc in enumerate(tools_called, start=1):
                st.markdown(f"**{idx}. `{tc['name']}`**")
                st.json({"arguments": tc["arguments"], "result": tc["result"]})
        else:
            st.caption("No tools were called on this turn.")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_trace(
                msg.get("citations", []),
                msg.get("tools_called", []),
                msg.get("provider", ""),
            )

if prompt := st.chat_input("Ask about policies, order status, or escalations..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Running {provider}..."):
            try:
                data = run_agent(prompt, st.session_state.session_id, provider)
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                st.stop()

        st.markdown(data["answer"])
        render_trace(data["citations"], data["tools_called"], data["provider"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": data["answer"],
                "citations": data["citations"],
                "tools_called": data["tools_called"],
                "provider": data["provider"],
            }
        )