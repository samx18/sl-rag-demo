"""
Amazon Nova LLM client via the Nova API (OpenAI-compatible).
"""

from openai import OpenAI
import config

NOVA_BASE_URL = "https://api.nova.amazon.com/v1"


def get_nova_client():
    return OpenAI(
        api_key=config.NOVA_API_KEY,
        base_url=NOVA_BASE_URL,
    )


def generate_response(query: str, context_chunks: list[dict], model_id: str | None = None) -> str:
    """
    Send a RAG prompt to Amazon Nova and return the response.

    The prompt includes retrieved context chunks and the user's question.
    """
    model_id = model_id or config.NOVA_MODEL_ID

    # Build context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk["metadata"].get("source", "unknown")
        context_parts.append(f"[Source: {source}]\n{chunk['text']}")
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "You are a helpful teaching assistant for a Machine Learning course. "
        "Answer the student's question using ONLY the provided context. "
        "If the context doesn't contain enough information, say so clearly. "
        "Cite which source document(s) you used in your answer."
    )

    user_message = f"""Context from knowledge base:

{context}

---

Student's question: {query}

Provide a clear, educational answer based on the context above."""

    try:
        client = get_nova_client()
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "403" in error_msg or "auth" in error_msg.lower():
            return (
                "**Authentication Error**: Check your `NOVA_API_KEY` in `.env`. "
                "Visit https://nova.amazon.com/dev to get your API key."
            )
        return f"**Error communicating with Amazon Nova**: {e}"
