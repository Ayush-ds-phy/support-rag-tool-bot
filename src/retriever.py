from pathlib import Path
from typing import Any
from src.ingest import DEFAULT_CHROMA_DIR, get_kb_collection

DEFAULT_MAX_DISTANCE = 0.66  # Calibrated after running scripts/tune_retrieval.py


def retrieve(
    query: str,
    k: int = 4,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
) -> list[dict[str, Any]]:
    collection = get_kb_collection(chroma_dir)
    total = collection.count()
    if total == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    hits: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        if dist <= max_distance:
            hits.append(
                {
                    "text": doc,
                    "source": meta["source"],
                    "section": meta["section"],
                    "distance": round(float(dist), 4),
                }
            )
    return hits