from typing import Any, Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.agent import SupportAgent

app = FastAPI(title="Support RAG + Tool Bot API", version="1.0.0")

# Keep one SupportAgent instance per provider so session history stays intact
_agents: dict[str, SupportAgent] = {}


def get_agent(provider: str) -> SupportAgent:
    if provider not in _agents:
        _agents[provider] = SupportAgent(provider=provider)
    return _agents[provider]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    provider: Literal["gemini", "groq"] = "gemini"


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]]
    tools_called: list[dict[str, Any]]
    provider: str


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        agent = get_agent(request.provider)
        result = agent.run(
            message=request.message,
            session_id=request.session_id,
        )
        return ChatResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc