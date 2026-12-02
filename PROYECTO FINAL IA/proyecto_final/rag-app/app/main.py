from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path
import tempfile

from app.config import settings
from app.chunk import split_into_chunks
from app.embed import embed_texts
from app.store import ChromaStore
from app.generate import generate_grounded_answer, rewrite_standalone_question
from scripts.fetch_tft_corpus import build_corpus_documents

app = FastAPI(title="RAG API - TFT Ranking y Composiciones", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = ChromaStore()


class ChatTurn(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=settings.default_top_k, ge=1, le=10)
    source_filter: str | None = None
    history: list[ChatTurn] = Field(default_factory=list)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chroma_healthy": store.is_healthy(),
        "indexed_chunks": store.count(),
        "sources": store.list_sources(),
        "embedding_model": settings.embedding_model,
        "generation_model": settings.generation_model,
    }


@app.post("/ingest")
async def ingest_documents(
    files: list[UploadFile] = File(default=[]),
    folder_path: str | None = Form(default=None),
    use_script: bool = Form(default=True),
) -> dict:
    docs_to_process: list[tuple[str, str]] = []

    if files:
        for up in files:
            raw_bytes = await up.read()
            filename = up.filename or "subido.md"
            if filename.lower().endswith(".pdf"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(raw_bytes)
                    tmp_path = tmp.name
                try:
                    from pypdf import PdfReader
                    reader = PdfReader(tmp_path)
                    extracted = "\n".join((page.extract_text() or "") for page in reader.pages)
                    docs_to_process.append((filename, extracted))
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            else:
                docs_to_process.append((filename, raw_bytes.decode("utf-8", errors="ignore")))
    elif folder_path and folder_path.strip():
        target_dir = Path(folder_path.strip())
        if not target_dir.exists() or not target_dir.is_dir():
            raise HTTPException(status_code=400, detail=f"Carpeta no válida: {folder_path}")
        for ext in ("*.md", "*.txt"):
            for fp in sorted(target_dir.glob(ext)):
                docs_to_process.append((fp.name, fp.read_text(encoding="utf-8", errors="ignore")))
    elif use_script:
        try:
            docs_to_process = build_corpus_documents()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Error al generar corpus desde script: {exc}")

    if not docs_to_process:
        raise HTTPException(status_code=400, detail="No se recibieron documentos válidos para indexar.")

    all_chunks: list[dict] = []
    for doc_name, content in docs_to_process:
        doc_chunks = split_into_chunks(
            text=content,
            chunk_size=300,
            overlap=60,
            source=doc_name,
        )
        all_chunks.extend(doc_chunks)

    if not all_chunks:
        raise HTTPException(status_code=400, detail="Los documentos no generaron chunks con texto útil.")

    vectors = embed_texts([c["text"] for c in all_chunks])
    indexed_count = store.upsert_chunks(all_chunks, vectors)

    return {
        "documents_processed": len(docs_to_process),
        "chunks_indexed": indexed_count,
        "total_chunks_in_store": store.count(),
    }


@app.post("/query")
def query_rag(payload: QueryRequest) -> dict:
    question_clean = payload.question.strip()
    if not question_clean:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    if store.count() == 0:
        return {
            "answer": "No hay documentos indexados todavía. Indexa el corpus primero.",
            "citations": [],
            "abstained": True,
            "rewritten_question": question_clean,
        }

    history_dicts = [{"role": t.role, "content": t.content} for t in payload.history]
    standalone_q = rewrite_standalone_question(question_clean, history_dicts)

    q_embedding = embed_texts([standalone_q])[0]
    chunks = store.query(
        query_embedding=q_embedding,
        query_text=standalone_q,
        top_k=payload.top_k,
        source_filter=payload.source_filter if payload.source_filter and payload.source_filter != "Todos" else None,
    )

    answer, abstained = generate_grounded_answer(
        question=standalone_q,
        chunks=chunks,
        history=history_dicts,
    )

    return {
        "answer": answer,
        "citations": [] if abstained else chunks,
        "abstained": abstained,
        "rewritten_question": standalone_q,
    }