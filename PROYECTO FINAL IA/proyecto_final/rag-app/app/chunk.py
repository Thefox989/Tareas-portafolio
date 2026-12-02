import re


def split_into_chunks(
    text: str,
    chunk_size: int = 550,
    overlap: int = 80,
    source: str = "documento",
) -> list[dict]:
    """Divide un documento en chunks semánticos agrupando secciones cortas para optimizar cuotas."""
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    sections = re.split(r"(?m)^##\s+", cleaned)
    raw_blocks: list[tuple[str, str]] = []

    if len(sections) == 1:
        raw_blocks.append(("General", cleaned))
    else:
        doc_header = sections[0].strip()
        for sec in sections[1:]:
            lines = sec.splitlines()
            sec_title = lines[0].strip() if lines else "Sección"
            sec_body = "\n".join(lines[1:]).strip()
            combined = f"## {sec_title}\n{sec_body}".strip()
            raw_blocks.append((sec_title, combined))

    # Agrupa bloques consecutivos pequeños hasta acercarse a chunk_size
    merged_blocks: list[tuple[str, str]] = []
    cur_titles: list[str] = []
    cur_text = ""

    for sec_title, block_text in raw_blocks:
        candidate = f"{cur_text}\n\n{block_text}".strip() if cur_text else block_text
        if len(candidate.split()) <= chunk_size:
            cur_titles.append(sec_title)
            cur_text = candidate
        else:
            if cur_text:
                title_label = " / ".join(cur_titles[:3]) + ("..." if len(cur_titles) > 3 else "")
                merged_blocks.append((title_label, cur_text))
            cur_titles = [sec_title]
            cur_text = block_text

    if cur_text:
        title_label = " / ".join(cur_titles[:3]) + ("..." if len(cur_titles) > 3 else "")
        merged_blocks.append((title_label, cur_text))

    chunks: list[dict] = []
    idx = 0

    for sec_title, block_text in merged_blocks:
        words = block_text.split()
        if not words:
            continue

        if len(words) <= int(chunk_size * 1.25):
            chunks.append(
                {
                    "id": f"{source}::chunk_{idx}",
                    "text": " ".join(words),
                    "source": source,
                    "section": sec_title,
                    "chunk_index": idx,
                }
            )
            idx += 1
            continue

        step = max(1, chunk_size - overlap)
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            piece = " ".join(words[start:end]).strip()
            if piece:
                chunks.append(
                    {
                        "id": f"{source}::chunk_{idx}",
                        "text": piece,
                        "source": source,
                        "section": sec_title,
                        "chunk_index": idx,
                    }
                )
                idx += 1
            if end == len(words):
                break
            start += step

    return chunks