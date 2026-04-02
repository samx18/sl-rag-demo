"""
RAG Demo App — Streamlit interface for hands-on RAG exploration.

Covers:
  1. Data ingestion with configurable chunking strategies
  2. Vector store inspection (ChromaDB)
  3. Interactive RAG Q&A with Amazon Nova
"""

import os
import streamlit as st

from chunking import CHUNKING_STRATEGIES
from ingestion import (
    get_chroma_client,
    ingest_documents,
    load_text_files,
    query_collection,
)
from nova_client import generate_response
import config

st.set_page_config(page_title="RAG Hands-On Lab", page_icon="🔍", layout="wide")

# ── Sidebar ──────────────────────────────────────────────────────────────
st.sidebar.title("RAG Lab Settings")
st.sidebar.markdown("---")

# Model selector
model_options = {
    "Nova Lite": "amazon.nova-lite-v1:0",
    "Nova Micro": "amazon.nova-micro-v1:0",
    "Nova Pro": "amazon.nova-pro-v1:0",
}
selected_model_label = st.sidebar.selectbox("Amazon Nova Model", list(model_options.keys()))
selected_model = model_options[selected_model_label]

# Number of chunks to retrieve
n_results = st.sidebar.slider("Chunks to retrieve", 1, 10, 3)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Credentials**: set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` "
    "in your `.env` file. See `.env.example`."
)

# ── Main content with tabs ───────────────────────────────────────────────
st.title("Retrieval-Augmented Generation (RAG) Lab")
st.caption("A hands-on demo: ingest documents, explore chunking strategies, and query with Amazon Nova.")

tab_ingest, tab_chunks, tab_query = st.tabs(
    ["1 - Data Ingestion", "2 - Chunk Explorer", "3 - RAG Q&A"]
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — Data Ingestion
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_ingest:
    st.header("Step 1: Ingest Documents into the Vector Store")

    st.markdown(
        """
        This step loads text documents, splits them into chunks using your chosen
        strategy, generates embeddings with **all-MiniLM-L6-v2**, and stores
        everything in **ChromaDB**.
        """
    )

    col_src, col_strat = st.columns(2)

    with col_src:
        st.subheader("Data Source")
        source_option = st.radio(
            "Choose source",
            ["Sample dataset (AI/ML articles)", "Upload your own files"],
        )

        if source_option == "Upload your own files":
            uploaded_files = st.file_uploader(
                "Upload .txt files", type=["txt"], accept_multiple_files=True
            )
        else:
            uploaded_files = None
            sample_dir = os.path.join("data", "sample")
            sample_files = sorted(f for f in os.listdir(sample_dir) if f.endswith(".txt"))
            st.info(f"**{len(sample_files)} sample files**: {', '.join(sample_files)}")

    with col_strat:
        st.subheader("Chunking Strategy")
        strategy_name = st.selectbox("Strategy", list(CHUNKING_STRATEGIES.keys()))
        strategy_info = CHUNKING_STRATEGIES[strategy_name]
        st.caption(strategy_info["description"])

        # Render parameter sliders dynamically
        strategy_params = {}
        for param_name, (min_val, max_val, default_val) in strategy_info["params"].items():
            label = param_name.replace("_", " ").title()
            strategy_params[param_name] = st.slider(label, min_val, max_val, default_val)

    if st.button("Ingest Documents", type="primary", use_container_width=True):
        with st.spinner("Loading, chunking, embedding, and storing..."):
            # Load documents
            if source_option == "Upload your own files" and uploaded_files:
                documents = [
                    {"filename": f.name, "content": f.read().decode("utf-8"), "source": f.name}
                    for f in uploaded_files
                ]
            else:
                documents = load_text_files(os.path.join("data", "sample"))

            if not documents:
                st.error("No documents to ingest. Upload files or use the sample dataset.")
            else:
                stats = ingest_documents(documents, strategy_name, strategy_params)
                st.success(f"Ingested **{stats['documents']}** documents into **{stats['total_chunks']}** chunks.")

                col_a, col_b = st.columns(2)
                col_a.metric("Total Chunks", stats["total_chunks"])
                col_b.metric("Avg Chunk Size (chars)", stats["avg_chunk_size"])

                st.markdown("**Chunks per document:**")
                for filename, count in stats["chunks_per_doc"].items():
                    st.write(f"- `{filename}`: {count} chunks")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — Chunk Explorer
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_chunks:
    st.header("Step 2: Explore Chunks in the Vector Store")

    st.markdown(
        """
        Inspect what was stored in ChromaDB. Compare how different chunking
        strategies split the same documents. Try re-ingesting with a different
        strategy and come back here to see the difference.
        """
    )

    try:
        client = get_chroma_client()
        collection = client.get_collection(config.COLLECTION_NAME)
        total = collection.count()
        st.info(f"Collection **{config.COLLECTION_NAME}** has **{total}** chunks.")

        if total > 0:
            # Preview chunks
            preview_count = st.slider("Chunks to preview", 1, min(total, 50), min(total, 10))
            data = collection.peek(limit=preview_count)

            for i in range(len(data["ids"])):
                meta = data["metadatas"][i]
                with st.expander(
                    f"Chunk {i+1} — {meta.get('source', '?')} "
                    f"(index {meta.get('chunk_index', '?')}, "
                    f"{meta.get('char_length', '?')} chars)"
                ):
                    st.text(data["documents"][i])
                    st.json(meta)

            # Similarity search test
            st.markdown("---")
            st.subheader("Test Similarity Search")
            test_query = st.text_input("Enter a test query to find similar chunks")
            if test_query:
                results = query_collection(test_query, n_results=n_results)
                for i, r in enumerate(results):
                    sim = 1 - r["distance"]  # cosine distance → similarity
                    with st.expander(
                        f"Result {i+1} — similarity {sim:.3f} — {r['metadata'].get('source', '?')}"
                    ):
                        st.text(r["text"])
    except Exception:
        st.warning("No data in the vector store yet. Go to **Step 1** to ingest documents first.")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — RAG Q&A
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_query:
    st.header("Step 3: Ask Questions (RAG)")

    st.markdown(
        """
        Type a question below. The system will:
        1. **Embed** your question using the same embedding model
        2. **Retrieve** the most relevant chunks from ChromaDB
        3. **Generate** an answer using Amazon Nova, grounded in the retrieved context
        """
    )

    # Check for credentials
    if config.AWS_ACCESS_KEY_ID == "your-access-key-here":
        st.warning(
            "AWS credentials not configured. Copy `.env.example` to `.env` and fill in "
            "your credentials. The retrieval step will still work, but generation requires "
            "valid credentials."
        )

    query = st.text_area("Your question", placeholder="e.g., What is the difference between CNNs and RNNs?")

    if st.button("Ask", type="primary") and query:
        # Retrieve
        with st.spinner("Retrieving relevant chunks..."):
            results = query_collection(query, n_results=n_results)

        if not results:
            st.error("No results found. Make sure you've ingested documents in Step 1.")
        else:
            # Show retrieved context
            with st.expander(f"Retrieved {len(results)} chunks", expanded=False):
                for i, r in enumerate(results):
                    sim = 1 - r["distance"]
                    st.markdown(f"**Chunk {i+1}** (similarity: {sim:.3f}, source: `{r['metadata'].get('source', '?')}`)")
                    st.text(r["text"][:500] + ("..." if len(r["text"]) > 500 else ""))
                    st.markdown("---")

            # Generate
            with st.spinner(f"Generating answer with {selected_model_label}..."):
                answer = generate_response(query, results, model_id=selected_model)

            st.markdown("### Answer")
            st.markdown(answer)

    # Conversation-style follow-ups
    st.markdown("---")
    st.subheader("Example Questions to Try")
    example_qs = [
        "What is backpropagation and how does it work?",
        "How does RAG reduce hallucination in LLMs?",
        "Compare cosine similarity and Euclidean distance for embeddings.",
        "What are the tradeoffs between different chunking strategies?",
        "Explain the Transformer self-attention mechanism.",
        "What is the bias-variance tradeoff?",
    ]
    for q in example_qs:
        st.markdown(f"- {q}")
