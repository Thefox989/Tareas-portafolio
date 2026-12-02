import re
import time
from google import genai
from google.genai import errors
from app.config import settings


def _get_client() -> genai.Client:
    if not settings.google_api_key:
        raise RuntimeError("Falta GOOGLE_API_KEY en el archivo .env")
    return genai.Client(api_key=settings.google_api_key)


def _extract_retry_seconds(exc: Exception, default: float = 62.0) -> float:
    msg = str(exc)
    match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
    if match:
        return max(15.0, float(match.group(1)) + 2.0)
    return default


def embed_texts(texts: list[str], batch_size: int = 20) -> list[list[float]]:
    """Genera embeddings respetando el límite gratuito de 100 textos/minuto."""
    if not texts:
        return []

    client = _get_client()
    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for attempt in range(5):
            try:
                response = client.models.embed_content(
                    model=settings.embedding_model,
                    contents=batch,
                )
                for emb in response.embeddings:
                    all_vectors.append(list(emb.values))
                # Pausa entre lotes si quedan más textos por procesar (máx ~80 textos/min)
                if start + batch_size < len(texts):
                    time.sleep(15.0)
                break
            except errors.APIError as exc:
                if exc.code in (429, 500, 503) and attempt < 4:
                    wait_s = _extract_retry_seconds(exc, default=62.0)
                    time.sleep(wait_s)
                    continue
                raise

    return all_vectors