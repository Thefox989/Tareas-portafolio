import time
from google import genai
from google.genai import errors, types
from app.config import settings

ABSTENTION_PHRASE = "No tengo evidencia suficiente en los documentos indexados para responder esta pregunta."
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-3-flash-preview"]


def _get_client() -> genai.Client:
    if not settings.google_api_key:
        raise RuntimeError("Falta GOOGLE_API_KEY en el archivo .env")
    return genai.Client(api_key=settings.google_api_key)


def _call_with_retry(
    client: genai.Client,
    prompt: str,
    system_instruction: str,
    temperature: float = 0.1,
) -> str:
    models_to_try = [settings.generation_model] + [
        m for m in FALLBACK_MODELS if m != settings.generation_model
    ]

    last_error = None
    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                return (response.text or "").strip()
            except errors.APIError as exc:
                last_error = exc
                if exc.code in (429, 503):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if exc.code == 404:
                    break
                raise

    raise RuntimeError(f"Los modelos de generación no están disponibles temporalmente: {last_error}")


def rewrite_standalone_question(question: str, history: list[dict] | None = None) -> str:
    """Convierte preguntas de seguimiento (ej. '¿Y qué tanque lleva?') en consultas autocontenidas."""
    q = question.strip()
    if not history or len(q.split()) > 14:
        return q

    recent = history[-4:]
    formatted_history = "\n".join(
        f"{msg.get('role', 'user').upper()}: {msg.get('content', '')}" for msg in recent
    )

    try:
        client = _get_client()
        sys_inst = (
            "Reescribe la última pregunta del usuario como una consulta breve, clara y autocontenida "
            "sobre Teamfight Tactics usando el historial reciente solo si hay pronombres o referencias implícitas "
            "(como 'ese campeón', 'su composición', 'qué tanque lleva'). "
            "No respondas la pregunta; devuelve únicamente la pregunta reescrita."
        )
        prompt = f"Historial reciente:\n{formatted_history}\n\nPregunta actual:\n{q}"
        rewritten = _call_with_retry(client, prompt, sys_inst, temperature=0.0)
        return rewritten if rewritten else q
    except Exception:
        return q


def _build_context(chunks: list[dict]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        sec = ch.get("section", "General")
        blocks.append(
            f"[{idx}] (fuente: {ch['source']} | sección: {sec} | chunk: {ch['chunk_index']} | score: {ch['score']})\n{ch['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_grounded_answer(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
) -> tuple[str, bool]:
    if not chunks or max(c["score"] for c in chunks) < settings.min_similarity_score:
        return ABSTENTION_PHRASE, True

    client = _get_client()
    context_text = _build_context(chunks)

    history_block = ""
    if history:
        recent_turns = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-4:]
        )
        history_block = f"Contexto conversacional previo (solo para mantener coherencia del hilo):\n{recent_turns}\n\n"

    system_instruction = (
        "Eres un asistente especializado en Teamfight Tactics que responde EXCLUSIVAMENTE con la evidencia "
        "proporcionada en los fragmentos numerados [1], [2], .... "
        "Reglas obligatorias:\n"
        "1. Escribe siempre en español claro, estructurado y conciso.\n"
        "2. Incluye citas entre corchetes como [1] o [2] junto a las afirmaciones respaldadas por cada fragmento.\n"
        "3. No uses conocimiento externo ni supongas datos ausentes en los fragmentos.\n"
        f'4. Si los fragmentos no contienen información suficiente para responder con seguridad, responde exactamente: "{ABSTENTION_PHRASE}"'
    )

    prompt = f"{history_block}Fragmentos recuperados:\n{context_text}\n\nPregunta del usuario:\n{question}"
    answer = _call_with_retry(client, prompt, system_instruction, temperature=0.1)

    if not answer or ABSTENTION_PHRASE.lower() in answer.lower():
        return ABSTENTION_PHRASE, True

    return answer, False