from src.ingest import ingest_kb
from src.retriever import retrieve

IN_SCOPE = [
    "Can I return a custom engraved desk mat if I changed my mind?",
    "How long do I have to send photos if my item arrived broken?",
    "Do you offer express shipping to a P.O. box?",
    "What happens if I send back a return without the original box?",
    "Does the warranty cover dropping my headphones in water?",
]

OUT_OF_SCOPE = [
    "Do you accept Bitcoin or cryptocurrency payments?",
    "Do you offer student or military discounts?",
    "What are your physical retail store hours in Tokyo?",
    "What is the best recipe for sourdough bread?",
    "Who won the FIFA World Cup in 2022?",
]


def evaluate_group(label: str, queries: list[str]) -> list[float]:
    print(f"\n=== {label} ===")
    top_distances: list[float] = []
    for q in queries:
        hits = retrieve(q, k=1, max_distance=2.0)  # Unfiltered to inspect raw distances
        top = hits[0]
        top_distances.append(top["distance"])
        print(f"  dist={top['distance']:.4f} | {top['source']} ({top['section']}) | {q}")
    return top_distances


if __name__ == "__main__":
    n = ingest_kb()
    print(f"Indexed {n} chunks.")

    in_dists = evaluate_group("IN-SCOPE (want LOW distance)", IN_SCOPE)
    out_dists = evaluate_group("OUT-OF-SCOPE (want HIGH distance)", OUT_OF_SCOPE)

    print("\n--- Calibration Window ---")
    print(f"Highest in-scope distance:    {max(in_dists):.4f}")
    print(f"Lowest out-of-scope distance: {min(out_dists):.4f}")