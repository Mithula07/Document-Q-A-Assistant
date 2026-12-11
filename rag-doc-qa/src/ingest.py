"""Step 1: load documents -> chunk -> embed -> store in ChromaDB.
Run:  python -m src.ingest
"""
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src import config


def load_documents():
    """Return a list of {text, source, page}. PDFs are split per page so we can cite page numbers."""
    docs = []
    for path in sorted(config.DATA_DIR.iterdir()):
        if path.suffix.lower() == ".pdf":
            for i, page in enumerate(PdfReader(str(path)).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"text": text, "source": path.name, "page": i})
        elif path.suffix.lower() in {".txt", ".md"}:
            docs.append({"text": path.read_text(encoding="utf-8"), "source": path.name, "page": 1})
    return docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # prefer paragraph, then sentence breaks
    )
    chunks = []
    for d in docs:
        for i, piece in enumerate(splitter.split_text(d["text"])):
            chunks.append({
                "id": f'{d["source"]}-p{d["page"]}-c{i}',
                "text": piece,
                "source": d["source"],
                "page": d["page"],
            })
    return chunks


def build_index():
    docs = load_documents()
    if not docs:
        raise SystemExit(f"No .pdf/.txt/.md files found in {config.DATA_DIR}")
    chunks = chunk_documents(docs)
    print(f"Loaded {len(docs)} pages/files -> {len(chunks)} chunks")

    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = model.encode(
        [c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True
    )

    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    try:
        client.delete_collection(config.COLLECTION)  # clean rebuild
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    print(f"Stored {col.count()} chunks in {config.DB_DIR}")


if __name__ == "__main__":
    build_index()
