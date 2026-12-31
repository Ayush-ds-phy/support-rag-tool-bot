import json
from pathlib import Path
import re
import time
from typing import Any
import pytest
from src.agent import SupportAgent
from src.db import get_connection, init_schema, seed_orders
from src.ingest import DEFAULT_CHROMA_DIR, ingest_kb

CASES_PATH = Path("evals/cases.json")
CASES: list[dict[str, Any]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))

REFUSAL_MARKERS = (
    "cannot",
    "can't",
    "unable",
    "don't",
    "do not",
    "outside",
    "out of scope",
    "not covered",
    "not assist",
    "not able",
    "sorry",
)


def run_with_backoff(
    agent: SupportAgent, query: str, max_retries: int = 3
) -> tuple[dict[str, Any], float]:
    """Run agent.run() with automatic retry on 429/503 rate limits."""
    for attempt in range(max_retries + 1):
        start = time.perf_counter()
        try:
            result = agent.run(query)
            latency_s = round(time.perf_counter() - start, 3)
            return result, latency_s
        except Exception as exc:
            msg = str(exc)
            is_transient = (
                "429" in msg
                or "RESOURCE_EXHAUSTED" in msg
                or "rate_limit" in msg.lower()
                or "503" in msg
            )
            if not is_transient or attempt == max_retries:
                raise
            match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
            wait_s = (float(match.group(1)) + 2.0) if match else 25.0
            time.sleep(wait_s)
    raise RuntimeError("Unreachable")


@pytest.fixture(scope="session", autouse=True)
def ensure_kb_indexed() -> None:
    ingest_kb(chroma_dir=DEFAULT_CHROMA_DIR)


@pytest.fixture(scope="session")
def eval_tracker(provider: str):
    records: list[dict[str, Any]] = []
    yield records

    out_path = Path(f"evals/results_{provider}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    provider_model = records[0]["provider_model"] if records else provider
    payload = {
        "provider": provider,
        "provider_model": provider_model,
        "cases": records,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_eval_case(
    case: dict[str, Any],
    provider: str,
    tmp_path: Path,
    eval_tracker: list[dict[str, Any]],
) -> None:
    db_path = tmp_path / f"{case['id']}.duckdb"
    init_schema(db_path)
    seed_orders(db_path)

    agent = SupportAgent(provider=provider, db_path=db_path)
    result, latency_s = run_with_backoff(agent, case["query"])

    # Pace free-tier requests outside latency measurement
    if result["citations"] or result["tools_called"]:
        time.sleep(3.5)

    passed = False
    error_detail = ""
    try:
        bucket = case["bucket"]

        if bucket == "retrieval":
            cited_sources = [c["source"] for c in result["citations"]]
            assert case["expected_source"] in cited_sources, (
                f"Expected {case['expected_source']} in citations, got {cited_sources}"
            )
            answer_norm = re.sub(r"[\s\u00a0\u202f]+", " ", result["answer"].lower()).replace(" %", "%")
            for kw in case.get("expected_keywords", []):
                assert kw.lower() in answer_norm, (
                    f"Expected keyword '{kw}' in answer: {result['answer']}"
                )
            any_kws = case.get("expected_any_keywords", [])
            if any_kws:
                assert any(kw.lower() in answer_norm for kw in any_kws), (
                    f"Expected one of {any_kws} in answer: {result['answer']}"
                )
        elif bucket == "tool_calling":
            called_names = [t["name"] for t in result["tools_called"]]
            for expected_tool in case["expected_tools"]:
                assert expected_tool in called_names, (
                    f"Expected tool '{expected_tool}', got {called_names}"
                )

            extracted_ids = [
                str(t["arguments"].get("order_id", "")).strip().upper()
                for t in result["tools_called"]
            ]
            assert case["expected_order_id"].upper() in extracted_ids, (
                f"Expected order_id '{case['expected_order_id']}', got {extracted_ids}"
            )

            with get_connection(db_path) as con:
                ticket_rows = con.execute(
                    "SELECT ticket_id, order_id, reason FROM escalation_tickets WHERE order_id = ?",
                    [case["expected_order_id"].upper()],
                ).fetchall()

            if case["expect_ticket_persisted"]:
                assert len(ticket_rows) >= 1, (
                    f"Expected persisted escalation ticket for {case['expected_order_id']} in DuckDB"
                )
            else:
                assert len(ticket_rows) == 0, (
                    f"Did not expect a persisted ticket for {case['expected_order_id']}, found {ticket_rows}"
                )

        elif bucket == "refusal":
            answer_lower = result["answer"].lower()
            assert any(marker in answer_lower for marker in REFUSAL_MARKERS), (
                f"Expected explicit refusal wording, got: {result['answer']}"
            )
            invented_numbers = re.findall(r"\d+", result["answer"])
            assert len(invented_numbers) == 0, (
                f"Refusal must contain zero invented numbers, found {invented_numbers} in: {result['answer']}"
            )
            assert len(result["tools_called"]) == 0, (
                f"Refusal should not call tools, called: {result['tools_called']}"
            )

        passed = True
    except AssertionError as exc:
        error_detail = str(exc)
        raise
    finally:
        eval_tracker.append(
            {
                "id": case["id"],
                "bucket": case["bucket"],
                "passed": passed,
                "latency_s": latency_s,
                "provider_model": result["provider"],
                "error": error_detail,
            }
        )