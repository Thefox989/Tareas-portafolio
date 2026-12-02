import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    generation_model: str = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")
    chroma_path: str = os.getenv("CHROMA_PATH", "./chroma")
    collection_name: str = os.getenv("COLLECTION_NAME", "tft_rag_docs")
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "4"))
    min_similarity_score: float = float(os.getenv("MIN_SIMILARITY_SCORE", "0.35"))


settings = Settings()