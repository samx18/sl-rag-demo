"""
Chunking strategies for RAG document processing.

This module demonstrates four common approaches to splitting documents
into chunks for embedding and retrieval.
"""

import re


def fixed_size_chunking(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into fixed-size character chunks with overlap.

    The simplest strategy: split every N characters regardless of content.
    Fast but can break mid-sentence or mid-word.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]


def sentence_based_chunking(text: str, max_chunk_size: int = 500, overlap_sentences: int = 1) -> list[str]:
    """
    Split text into chunks of complete sentences.

    Preserves grammatical boundaries. Each chunk contains whole sentences
    up to the max size, with optional sentence overlap between chunks.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_chunk_sentences = []
    current_size = 0

    for sentence in sentences:
        if current_size + len(sentence) > max_chunk_size and current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))
            # Keep last N sentences as overlap
            current_chunk_sentences = current_chunk_sentences[-overlap_sentences:] if overlap_sentences > 0 else []
            current_size = sum(len(s) for s in current_chunk_sentences)

        current_chunk_sentences.append(sentence)
        current_size += len(sentence)

    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))

    return chunks


def recursive_character_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Recursively split text using a hierarchy of separators.

    Tries paragraph breaks first, then sentences, then words, then characters.
    This produces the most semantically coherent chunks of the simple strategies.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if not text or len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    # Try each separator in order of preference
    for sep in separators:
        if sep and sep in text:
            parts = text.split(sep)
            break
    else:
        # No separator found, force split
        return fixed_size_chunking(text, chunk_size, overlap)

    chunks = []
    current = ""

    for part in parts:
        candidate = current + sep + part if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            # If the part itself is too large, recurse with next separator
            if len(part) > chunk_size:
                remaining_seps = separators[separators.index(sep) + 1:]
                sub_chunks = recursive_character_chunking(part, chunk_size, overlap, remaining_seps)
                chunks.extend(sub_chunks)
                current = ""
            else:
                # Start new chunk with overlap from previous
                if overlap > 0 and chunks:
                    overlap_text = chunks[-1][-overlap:]
                    current = overlap_text + sep + part
                else:
                    current = part

    if current and current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if c]


def paragraph_chunking(text: str, max_chunk_size: int = 1000) -> list[str]:
    """
    Split text at paragraph boundaries (double newlines).

    Preserves the author's original document structure. Merges small
    paragraphs together up to max_chunk_size; splits oversized paragraphs
    using sentence-based fallback.
    """
    paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chunk_size:
            if current:
                chunks.append(current)
                current = ""
            # Fall back to sentence splitting for oversized paragraphs
            chunks.extend(sentence_based_chunking(para, max_chunk_size))
        elif len(current) + len(para) + 2 > max_chunk_size:
            if current:
                chunks.append(current)
            current = para
        else:
            current = current + "\n\n" + para if current else para

    if current:
        chunks.append(current)

    return [c for c in chunks if c]


# Registry for the UI
CHUNKING_STRATEGIES = {
    "Fixed Size": {
        "fn": fixed_size_chunking,
        "description": "Splits text every N characters. Simplest approach but may break mid-sentence.",
        "params": {"chunk_size": (100, 2000, 500), "overlap": (0, 200, 50)},
    },
    "Sentence-Based": {
        "fn": sentence_based_chunking,
        "description": "Groups complete sentences into chunks. Preserves grammatical coherence.",
        "params": {"max_chunk_size": (100, 2000, 500), "overlap_sentences": (0, 5, 1)},
    },
    "Recursive Character": {
        "fn": recursive_character_chunking,
        "description": "Tries paragraph → sentence → word → character splits. Best general-purpose strategy.",
        "params": {"chunk_size": (100, 2000, 500), "overlap": (0, 200, 50)},
    },
    "Paragraph": {
        "fn": paragraph_chunking,
        "description": "Preserves paragraph boundaries. Good for well-structured documents.",
        "params": {"max_chunk_size": (200, 3000, 1000)},
    },
}
