# Sistema RAG — Ranking de TFT (Objetos y Artefactos)

Aplicación de Generación Aumentada por Recuperación (RAG) especializada en campeones, objetos base/ofensivos, artefactos y sinergias de **Teamfight Tactics (TFT)**, construida con **FastAPI**, **Streamlit** y **ChromaDB**.

## Arquitectura

```text
Usuario
  └── Streamlit (puerto 8501) — Chat con memoria y pestaña de evaluación
        └── HTTP JSON
              └── FastAPI (puerto 8000) — /health, /ingest, /query, /evaluate
                    ├── Google AI  → embeddings (gemini-embedding-001)
                    ├── ChromaDB   → persistencia local en disco y recuperación
                    └── Google AI  → generación anclada con citas (gemini-3.5-flash-lite / gemini-2.5-flash)