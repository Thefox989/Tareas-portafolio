import time
import httpx
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG TFT - Asistente y Evaluación", page_icon="♟️", layout="wide")
st.title("Asistente RAG de Teamfight Tactics")
st.caption("Consulta composiciones, sinergias, campeones y objetos del set actual con evidencia verificable.")

# --- BARRA LATERAL ---
with st.sidebar:
    st.header("Estado del sistema")
    health_data = None
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=5.0)
        if r.status_code == 200:
            health_data = r.json()
    except Exception:
        health_data = None

    if health_data:
        st.success("Backend FastAPI conectado")
        st.metric("Chunks indexados", health_data.get("indexed_chunks", 0))
        st.caption(f"Embeddings: `{health_data.get('embedding_model')}`")
        st.caption(f"Generación: `{health_data.get('generation_model')}`")
    else:
        st.error("Backend desconectado (inicia uvicorn en puerto 8000)")

    st.divider()
    st.subheader("1. Ingesta automática desde script")
    uploaded_files = st.file_uploader(
        "Opcional: sube archivos (.md, .txt, .pdf)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )

    if st.button("Generar e indexar desde script", type="primary", use_container_width=True):
        try:
            multipart_files = [
                ("files", (f.name, f.getvalue(), "application/octet-stream"))
                for f in (uploaded_files or [])
            ]
            data_payload = {"use_script": "false" if multipart_files else "true"}
            with st.spinner("Ejecutando script, generando embeddings y guardando en ChromaDB..."):
                resp = httpx.post(
                    f"{API_BASE}/ingest",
                    files=multipart_files,
                    data=data_payload,
                    timeout=360.0,
                )
            if resp.status_code == 200:
                info = resp.json()
                st.success(
                    f"Indexados {info['chunks_indexed']} chunks de {info['documents_processed']} documento(s). "
                    f"Total en índice: {info['total_chunks_in_store']}."
                )
                st.rerun()
            else:
                st.error(f"Error al indexar: {resp.text}")
        except Exception as exc:
            st.error(f"Error en /ingest: {exc}")

    st.divider()
    st.subheader("2. Parámetros de búsqueda")
    top_k = st.slider("Top-K fragmentos", min_value=1, max_value=8, value=4)
    available_sources = ["Todos"] + (health_data.get("sources", []) if health_data else [])
    source_filter = st.selectbox("Filtrar por documento", options=available_sources)

    if st.button("Limpiar historial del chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- PESTAÑAS PRINCIPALES ---
tab_chat, tab_eval = st.tabs(["Chat RAG con memoria", "Evaluación del sistema"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("rewritten") and msg["rewritten"] != msg.get("original"):
                st.caption(f"Consulta reescrita con contexto: _{msg['rewritten']}_")
            if msg.get("citations"):
                with st.expander(f"Ver evidencia recuperada ({len(msg['citations'])} fragmentos)"):
                    for c in msg["citations"]:
                        st.markdown(
                            f"**[{c['index']}] {c['source']}** · Sección: `{c.get('section', 'General')}` "
                            f"· Score híbrido: `{c['score']}`"
                        )
                        st.write(c["text"])
                        st.divider()

    user_prompt = st.chat_input("Pregunta sobre campeones, sinergias, composiciones u objetos de TFT...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Recuperando evidencia y generando respuesta..."):
                try:
                    t0 = time.perf_counter()
                    resp = httpx.post(
                        f"{API_BASE}/query",
                        json={
                            "question": user_prompt,
                            "top_k": top_k,
                            "source_filter": source_filter,
                            "history": history_payload,
                        },
                        timeout=60.0,
                    )
                    elapsed = round(time.perf_counter() - t0, 2)
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data["answer"]
                        citations = data.get("citations", [])
                        rewritten = data.get("rewritten_question", user_prompt)

                        st.markdown(answer)
                        st.caption(f"Tiempo de respuesta: {elapsed}s")
                        if rewritten != user_prompt:
                            st.caption(f"Consulta reescrita con contexto: _{rewritten}_")

                        if citations:
                            with st.expander(f"Ver evidencia recuperada ({len(citations)} fragmentos)"):
                                for c in citations:
                                    st.markdown(
                                        f"**[{c['index']}] {c['source']}** · Sección: `{c.get('section', 'General')}` "
                                        f"· Score híbrido: `{c['score']}`"
                                    )
                                    st.write(c["text"])
                                    st.divider()

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "citations": citations,
                                "rewritten": rewritten,
                                "original": user_prompt,
                            }
                        )
                    else:
                        st.error(f"Error en consulta: {resp.text}")
                except Exception as exc:
                    st.error(f"No se pudo consultar el backend: {exc}")

with tab_eval:
    st.subheader("Batería de evaluación automatizada")
    st.write(
        "Ejecuta consultas de prueba (respondibles y fuera de dominio) para medir tasa de respuesta, "
        "abstención correcta y latencia promedio."
    )

    sample_cases = [
        {"question": "¿Qué campeones son de coste 4 o 5 en el set actual?", "expect_answer": True},
        {"question": "¿Qué objetos o artefactos existen en el catálogo?", "expect_answer": True},
        {"question": "¿Qué sinergias y umbrales de activación hay en el set?", "expect_answer": True},
        {"question": "¿Cuál es la receta para preparar panuchos yucatecos?", "expect_answer": False},
        {"question": "¿Quién ganó la final del mundial de fútbol de 1998?", "expect_answer": False},
    ]

    if st.button("Ejecutar batería de evaluación", type="primary"):
        rows = []
        latencies = []
        passed = 0

        progress = st.progress(0)
        for idx, case in enumerate(sample_cases, start=1):
            t0 = time.perf_counter()
            r = httpx.post(
                f"{API_BASE}/query",
                json={"question": case["question"], "top_k": top_k},
                timeout=60.0,
            )
            dt = round(time.perf_counter() - t0, 2)
            latencies.append(dt)

            if r.status_code == 200:
                res = r.json()
                abstained = res.get("abstained", False)
                ok = (not abstained) if case["expect_answer"] else abstained
                if ok:
                    passed += 1
                rows.append(
                    {
                        "Pregunta": case["question"],
                        "Esperado": "Responder con citas" if case["expect_answer"] else "Abstenerse",
                        "Resultado": "Abstuvo" if abstained else f"Respondió ({len(res.get('citations', []))} citas)",
                        "Cumple": "Sí" if ok else "No",
                        "Latencia (s)": dt,
                    }
                )
            progress.progress(idx / len(sample_cases))

        c1, c2, c3 = st.columns(3)
        c1.metric("Casos aprobados", f"{passed}/{len(sample_cases)}")
        c2.metric("Precisión de comportamiento", f"{round((passed / len(sample_cases)) * 100)}%")
        c3.metric("Latencia promedio", f"{round(sum(latencies) / len(latencies), 2)} s")
        st.dataframe(rows, use_container_width=True)
        