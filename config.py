import os
from dotenv import load_dotenv

load_dotenv()

NOVA_API_KEY = os.getenv("NOVA_API_KEY", "your-api-key-here")
NOVA_MODEL_ID = os.getenv("NOVA_MODEL_ID", "nova-2-lite-v1")

CHROMA_PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "rag_demo"
