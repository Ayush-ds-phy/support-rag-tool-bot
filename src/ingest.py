from pathlib import Path
import chromadb

DEFAULT_KB_DIR = Path("data/kb")
DEFAULT_CHROMA_DIR = Path("data/chroma")
COLLECTION_NAME = "kb_policies"


def chunk_markdown(file_path: Path) -> list[dict]:
    """Split a Markdown policy file by ## and ### headings, preserving hierarchy."""
    lines = file_path.read_text(encoding="utf-8").splitlines()

    doc_title = file_path.stem.replace("_", " ").title()
    current_h2 = ""
    current_h3 = ""
    buffer: list[str] = []
    chunks: list[dict] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if not body:
            return
        section_parts = [p for p in (current_h2, current_h3) if p]
        section = " / ".join(section_parts) if section_parts else "Overview"
        chunks.append(
            {
                "id": f"{file_path.stem}::chunk_{len(chunks)}",
                "text": f"{doc_title} - {section}\n{body}",
                "metadata": {
                    "source": file_path.name,
                    "section": section,
                },
            }
        )

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("##"):
            doc_title = stripped[2:].strip()
        elif stripped.startswith("## ") and not stripped.startswith("###"):
            flush()
            buffer = []
            current_h2 = stripped[3:].strip()
            current_h3 = ""
        elif stripped.startswith("### "):
            flush()
            buffer = []
            current_h3 = stripped[4:].strip()
        else:
            buffer.append(line)

    flush()
    return chunks


def get_kb_collection(chroma_dir: Path | str = DEFAULT_CHROMA_DIR):
    chroma_path = Path(chroma_dir)
    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )


def ingest_kb(
    kb_dir: Path | str = DEFAULT_KB_DIR,
    chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
) -> int:
    kb_path = Path(kb_dir)
    md_files = sorted(kb_path.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown files found in {kb_path}")

    all_chunks: list[dict] = []
    for md_file in md_files:
        all_chunks.extend(chunk_markdown(md_file))

    collection = get_kb_collection(chroma_dir)
    collection.upsert(
        ids=[c["id"] for c in all_chunks],
        documents=[c["text"] for c in all_chunks],
        metadatas=[c["metadata"] for c in all_chunks],
    )
    return len(all_chunks)


if __name__ == "__main__":
    count = ingest_kb()
    print(f"Indexed {count} policy chunks into {DEFAULT_CHROMA_DIR}")