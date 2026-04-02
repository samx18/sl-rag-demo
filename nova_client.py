"""
Amazon Nova LLM client via AWS Bedrock.
"""

import json
import boto3
import config


def get_bedrock_client():
    return boto3.client(
        "bedrock-runtime",
        region_name=config.AWS_DEFAULT_REGION,
        aws_access_key_id=config.AWS_ACCESS_KEY_ID,
        aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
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

    # Amazon Nova uses the Bedrock Converse API
    try:
        client = get_bedrock_client()
        response = client.converse(
            modelId=model_id,
            system=[{"text": system_prompt}],
            messages=[
                {"role": "user", "content": [{"text": user_message}]},
            ],
            inferenceConfig={
                "maxTokens": 1024,
                "temperature": 0.3,
            },
        )
        return response["output"]["message"]["content"][0]["text"]

    except client.exceptions.ClientError as e:
        error_code = e.response["Error"]["Code"]
        if error_code == "AccessDeniedException":
            return (
                "**Authentication Error**: Check your AWS credentials in `.env`. "
                "Make sure you have access to Amazon Nova models in your AWS account. "
                "Visit https://nova.amazon.com/dev for setup instructions."
            )
        return f"**AWS Error** ({error_code}): {e.response['Error']['Message']}"
    except Exception as e:
        return f"**Error communicating with Amazon Nova**: {e}"
