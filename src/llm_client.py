from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import os
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

load_dotenv()


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_content: Any = None  # Preserves provider metadata (e.g. Gemini thought_signature)


class BaseLLMClient(ABC):
    provider_name: str

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send normalized messages + optional tool schemas and return a normalized response."""


class GeminiClient(BaseLLMClient):
    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self.provider_name = f"gemini:{self.model}"
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Missing GEMINI_API_KEY in environment or .env file.")
        self.client = genai.Client(api_key=key)

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        system_parts: list[str] = []
        contents: list[types.Content] = []

        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg["role"]

            if role == "system":
                system_parts.append(msg["content"])
                i += 1
            elif role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )
                i += 1
            elif role == "assistant":
                if msg.get("raw_content") is not None:
                    contents.append(msg["raw_content"])
                else:
                    contents.append(
                        types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=msg.get("content", ""))],
                        )
                    )
                i += 1
            elif role == "tool":
                # Bundle consecutive tool results into one turn so parallel calls match cleanly
                tool_parts: list[types.Part] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tmsg = messages[i]
                    fn_resp_kwargs: dict[str, Any] = {
                        "name": tmsg["name"],
                        "response": {"result": tmsg["content"]},
                    }
                    if tmsg.get("tool_call_id"):
                        fn_resp_kwargs["id"] = tmsg["tool_call_id"]
                    tool_parts.append(
                        types.Part(function_response=types.FunctionResponse(**fn_resp_kwargs))
                    )
                    i += 1
                contents.append(types.Content(role="user", parts=tool_parts))
            else:
                i += 1

        config_kwargs: dict[str, Any] = {}
        if system_parts:
            config_kwargs["system_instruction"] = "\n\n".join(system_parts)

        if tools:
            declarations = [
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters_json_schema=t["parameters"],
                )
                for t in tools
            ]
            config_kwargs["tools"] = [types.Tool(function_declarations=declarations)]

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )

        candidate_content = response.candidates[0].content if response.candidates else None
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []

        if candidate_content and candidate_content.parts:
            for part in candidate_content.parts:
                if getattr(part, "thought", False):
                    continue
                if part.text:
                    text_chunks.append(part.text)
                if part.function_call:
                    fc = part.function_call
                    tool_calls.append(
                        ToolCall(
                            id=fc.id or "",
                            name=fc.name,
                            arguments=dict(fc.args or {}),
                        )
                    )

        return LLMResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            raw_content=candidate_content,
        )


class GroqClient(BaseLLMClient):
    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self.provider_name = f"groq:{self.model}"
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing GROQ_API_KEY in environment or .env file.")
        self.client = Groq(api_key=key)

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        groq_messages: list[dict[str, Any]] = []

        for msg in messages:
            role = msg["role"]
            if role in ("system", "user"):
                groq_messages.append({"role": role, "content": msg["content"]})
            elif role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg["tool_calls"]
                    ]
                groq_messages.append(entry)
            elif role == "tool":
                groq_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg["tool_call_id"],
                        "name": msg["name"],
                        "content": json.dumps(msg["content"]),
                    }
                )

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": groq_messages,
            "temperature": 0,
        }

        if tools:
            request_kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
            request_kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**request_kwargs)
        message = response.choices[0].message

        tool_calls: list[ToolCall] = []
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(
                    ToolCall(id=tc.id, name=tc.function.name, arguments=args)
                )

        return LLMResponse(
            text=(message.content or "").strip(),
            tool_calls=tool_calls,
        )


def get_llm_client(provider: str = "gemini") -> BaseLLMClient:
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return GeminiClient()
    if normalized == "groq":
        return GroqClient()
    raise ValueError(f"Unsupported provider '{provider}'. Choose 'gemini' or 'groq'.")