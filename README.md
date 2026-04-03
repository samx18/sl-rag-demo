# RAG Hands-On Lab

A Streamlit app demonstrating Retrieval-Augmented Generation (RAG) with Amazon Nova and ChromaDB.

## What You'll Learn

- **Data Ingestion** — load documents, chunk them with different strategies, embed with sentence-transformers, and store in ChromaDB
- **Chunking Strategies** — compare Fixed Size, Sentence-Based, Recursive Character, and Paragraph chunking side by side
- **Vector Search** — query ChromaDB to find semantically similar chunks
- **RAG Q&A** — ask questions answered by Amazon Nova, grounded in retrieved context

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- AWS credentials with access to Amazon Nova models ([nova.amazon.com/dev](https://nova.amazon.com/dev))

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Configure credentials
cp .env.example .env
# Edit .env with your AWS credentials

# 3. Run the app
uv run streamlit run app.py
```

## Project Structure

```
sl-rag-demo/
├── app.py                  # Streamlit UI (3 tabs: Ingest, Explore, Q&A)
├── chunking.py             # 4 chunking strategies with explanations
├── ingestion.py            # Document loading, embedding, ChromaDB storage
├── nova_client.py          # Amazon Nova (Bedrock) client
├── config.py               # Environment variable configuration
├── data/sample/            # Sample AI/ML articles (public domain)
├── .env.example            # Credential template
└── pyproject.toml          # uv/pip dependencies
```

## Chunking Strategies

| Strategy | How It Works | Best For |
|---|---|---|
| **Fixed Size** | Splits every N characters | Baseline comparison |
| **Sentence-Based** | Groups whole sentences up to a limit | Q&A, conversational text |
| **Recursive Character** | Tries paragraph → sentence → word splits | General-purpose (recommended) |
| **Paragraph** | Splits at paragraph boundaries | Well-structured documents |

## Lab Exercises

1. **Ingest & Compare**: Ingest the sample dataset with each chunking strategy. How does chunk count and average size change?
2. **Similarity Search**: In the Chunk Explorer, search for "attention mechanism". Which chunking strategy retrieves the most relevant chunk?
3. **Parameter Tuning**: Try different chunk sizes (200 vs 500 vs 1000). How does this affect retrieval quality?
4. **RAG Q&A**: Ask the same question with different chunking strategies. Does the answer quality change?
5. **Custom Data**: Upload your own text files and see how the system handles different document types.

## Tech Stack

- **LLM**: Amazon Nova (via nova.amazon.com)
- **Embeddings**: all-MiniLM-L6-v2 (sentence-transformers, runs locally)
- **Vector DB**: ChromaDB (persistent, local)
- **UI**: Streamlit
- **Package Manager**: uv
