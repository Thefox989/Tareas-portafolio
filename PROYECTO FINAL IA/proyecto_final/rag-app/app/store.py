import re
from pathlib import Path
import chromadb
from app.config import settings


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z0-9áéíóúñÁÉÍÓÚÑ']+", text.lower())
        if len(tok) > 2
    }


def _lexical_overlap_score(query: str, document: str) -> float:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0
    d_tokens = _tokenize(document)
    if not d_tokens:
        return 0.0
    return len(q_tokens & d_tokens) / len(q_tokens)


class ChromaStore:
    def __init__(self) -> None:
        Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=settings.chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def is_healthy(self) -> bool:
        try:
            self.collection.count()
            return True
        except Exception:
            return False

    def count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> list[str]:
        try:
            data = self.collection.get(include=["metadatas"])
            metadatas = data.get("metadatas") or []
            sources = sorted(
                {m.get("source", "") for m in metadatas if isinstance(m, dict) and m.get("source")}
            )
            return sources
        except Exception:
            return []

    def upsert_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0

        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source": c["source"],
                "section": c.get("section", "General"),
                "chunk_index": int(c["chunk_index"]),
            }
            for c in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        query_embedding: list[float],
        query_text: str = "",
        top_k: int = 4,
        source_filter: str | None = None,
    ) -> list[dict]:
        total = self.collection.count()
        if total == 0:
            return []

        where_clause = {"source": source_filter} if source_filter else None
        candidate_k = min(total, max(top_k * 2, top_k))

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        scored_items: list[dict] = []
        for idx, doc_id in enumerate(ids):
            dist = float(dists[idx]) if idx < len(dists) else 1.0
            vector_score = round(max(0.0, min(1.0, 1.0 - dist)), 4)
            doc_text = docs[idx] if idx < len(docs) else ""
            meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}

            lex_score = _lexical_overlap_score(query_text, f"{meta.get('section', '')} {doc_text}")
            hybrid_score = round(0.75 * vector_score + 0.25 * lex_score, 4)

            scored_items.append(
                {
                    "index": 0,
                    "id": doc_id,
                    "source": meta.get("source", "desconocido"),
                    "section": meta.get("section", "General"),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "text": doc_text,
                    "score": hybrid_score,
                    "vector_score": vector_score,
                }
            )

        scored_items.sort(key=lambda item: item["score"], reverse=True)
        final_items = scored_items[:top_k]
        for rank, item in enumerate(final_items, start=1):
            item["index"] = rank

        return final_items