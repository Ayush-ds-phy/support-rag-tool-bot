import uuid
import httpx
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(page_title="Support RAG + Tool Bot", layout="centered")
st.title("Grounded Support Agent")
st.caption("RAG over Markdown policies (ChromaDB) + live order tools (DuckDB)")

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
                resp = httpx.post(
                    API_URL,
                    json={
                        "message": prompt,
                        "session_id": st.session_state.session_id,
                        "provider": provider,
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                data = resp.json()
            except httpx.ConnectError:
                st.error(
                    "Could not reach the FastAPI server at http://127.0.0.1:8000. "
                    "Start it first with: `uvicorn src.api:app --reload`"
                )
                st.stop()
            except httpx.HTTPStatusError as exc:
                st.error(f"API error ({exc.response.status_code}): {exc.response.text}")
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