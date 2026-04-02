"""
Data ingestion pipeline: load documents, chunk them, embed, and store in ChromaDB.
"""

import os
import hashlib
import chromadb
from sentence_transformers import SentenceTransformer

import config
from chunking import CHUNKING_STRATEGIES


def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)


def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(config.EMBEDDING_MODEL)


def load_text_files(directory: str) -> list[dict]:
    """Load all .txt files from a directory."""
    documents = []
    for filename in sorted(os.listdir(directory)):
        if filename.endswith(".txt"):
            filepath = os.path.join(directory, filename)
            with open(filepath) as f:
                documents.append({
                    "filename": filename,
                    "content": f.read(),
                    "source": filepath,
                })
    return documents


def ingest_documents(
    documents: list[dict],
    strategy_name: str,
    strategy_params: dict,
    collection_name: str | None = None,
) -> dict:
    """
    Chunk documents, generate embeddings, and store in ChromaDB.

    Returns stats about the ingestion.
    """
    collection_name = collection_name or config.COLLECTION_NAME
    strategy = CHUNKING_STRATEGIES[strategy_name]
    chunk_fn = strategy["fn"]

    # Chunk all documents
    all_chunks = []
    for doc in documents:
        chunks = chunk_fn(doc["content"], **strategy_params)
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(f"{doc['filename']}_{i}_{chunk[:50]}".encode()).hexdigest()
            all_chunks.append({
                "id": chunk_id,
                "text": chunk,
                "metadata": {
                    "source": doc["filename"],
                    "chunk_index": i,
                    "strategy": strategy_name,
                    "char_length": len(chunk),
                },
            })

    if not all_chunks:
        return {"total_chunks": 0, "documents": 0}

    # Generate embeddings
    model = get_embedding_model()
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    # Store in ChromaDB
    client = get_chroma_client()

    # Delete existing collection if it exists, then create fresh
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # ChromaDB has a batch size limit, so add in batches
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[i : i + batch_size],
            metadatas=[c["metadata"] for c in batch],
        )

    return {
        "total_chunks": len(all_chunks),
        "documents": len(documents),
        "avg_chunk_size": sum(len(c["text"]) for c in all_chunks) // len(all_chunks),
        "chunks_per_doc": {
            doc["filename"]: sum(1 for c in all_chunks if c["metadata"]["source"] == doc["filename"])
            for doc in documents
        },
    }


def query_collection(
    query: str,
    n_results: int = 5,
    collection_name: str | None = None,
) -> list[dict]:
    """Query ChromaDB for relevant chunks."""
    collection_name = collection_name or config.COLLECTION_NAME
    client = get_chroma_client()

    try:
        collection = client.get_collection(collection_name)
    except Exception:
        return []

    model = get_embedding_model()
    query_embedding = model.encode([query], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })
    return retrieved
