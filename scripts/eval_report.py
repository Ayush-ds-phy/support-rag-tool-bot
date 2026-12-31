import json
from pathlib import Path

BUCKETS = [
    ("retrieval", "Retrieval Accuracy"),
    ("tool_calling", "Tool Calling + DB Persistence"),
    ("refusal", "Out-of-Scope Refusal"),
]


def load_summary(provider: str) -> dict | None:
    path = Path(f"evals/results_{provider}.json")
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def bucket_stats(cases: list[dict], bucket: str | None = None) -> tuple[int, int, float]:
    subset = [c for c in cases if bucket is None or c["bucket"] == bucket]
    passed = sum(1 for c in subset if c["passed"])
    total = len(subset)
    avg_lat = sum(c["latency_s"] for c in subset) / total if total else 0.0
    return passed, total, avg_lat


def fmt(passed: int, total: int, avg_lat: float) -> str:
    pct = (100.0 * passed / total) if total else 0.0
    return f"{passed}/{total} ({pct:.0f}%) — {avg_lat:.2f}s"


def main() -> None:
    g = load_summary("gemini")
    q = load_summary("groq")

    if not g or not q:
        missing = [p for p, d in (("gemini", g), ("groq", q)) if d is None]
        print(f"Missing result files for: {', '.join(missing)}. Run pytest for both providers first.")
        return

    g_label = g["provider_model"]
    q_label = q["provider_model"]

    print(f"| Evaluation Bucket | `{g_label}` (Pass Rate — Avg Latency) | `{q_label}` (Pass Rate — Avg Latency) |")
    print("| :--- | :---: | :---: |")

    for key, title in BUCKETS:
        gp, gt, gl = bucket_stats(g["cases"], key)
        qp, qt, ql = bucket_stats(q["cases"], key)
        print(f"| {title} | {fmt(gp, gt, gl)} | {fmt(qp, qt, ql)} |")

    gp, gt, gl = bucket_stats(g["cases"])
    qp, qt, ql = bucket_stats(q["cases"])
    print(f"| **Overall** | **{fmt(gp, gt, gl)}** | **{fmt(qp, qt, ql)}** |")


if __name__ == "__main__":
    main()