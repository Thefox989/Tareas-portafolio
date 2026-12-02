import re
import httpx

CDRAGON_TFT_URL = "https://raw.communitydragon.org/latest/cdragon/tft/es_mx.json"

CUSTOM_CORE_ITEMS: dict[str, list[str]] = {}

ROLE_LABELS = {
    "ADCarry": "Carry Físico (AD)",
    "APCarry": "Carry Mágico (AP)",
    "Tank": "Tanque / Línea Frontal",
    "Fighter": "Luchador (Bruiser)",
    "Assassin": "Asesino / Flanqueador",
}


def _clean_html(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<br\s*/?>", " ", str(text), flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = re.sub(r"@[^@]+@", "[valor escalable]", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _safe_str(val: object, default: str = "") -> str:
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def _safe_int(val: object, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _infer_role_key(champ: dict) -> str:
    raw_role = _safe_str(champ.get("role"))
    if raw_role in ROLE_LABELS:
        return raw_role
    stats = champ.get("stats") or {}
    rng = _safe_float(stats.get("range"), 1.0)
    mana = _safe_float(stats.get("mana"), 0.0)
    armor = _safe_float(stats.get("armor"), 0.0)
    if rng <= 1.5 and armor >= 45.0:
        return "Tank"
    if rng <= 1.5:
        return "Fighter"
    if 0.0 < mana <= 65.0:
        return "APCarry"
    return "ADCarry"


def _compute_champion_core_build(champ: dict, ab_desc: str) -> tuple[list[str], list[str], str]:
    name = _safe_str(champ.get("name"), "Desconocido")
    stats = champ.get("stats") or {}
    role_key = _infer_role_key(champ)
    desc_l = ab_desc.lower()

    mana = _safe_float(stats.get("mana"), 0.0)
    aspd = _safe_float(stats.get("attackSpeed"), 0.7)
    hp = _safe_float(stats.get("hp"), 0.0)
    armor = _safe_float(stats.get("armor"), 0.0)

    core: list[str] = []
    flex: list[str] = []
    reasons: list[str] = []

    if name in CUSTOM_CORE_ITEMS and CUSTOM_CORE_ITEMS[name]:
        core = list(CUSTOM_CORE_ITEMS[name])[:3]
        reasons.append("definición personalizada")

    if role_key == "APCarry":
        if not core:
            if 0.0 < mana <= 50.0:
                core.extend(["Mejora Azul", "Guantelete Deslumbrante"])
                reasons.append(f"maná bajo ({int(mana)})")
            else:
                core.extend(["Lanza de Shojin", "Guantelete Deslumbrante"])
                reasons.append(f"maná de {int(mana)}")

            if any(k in desc_l for k in ("área", "zona", "enemigos", "quem", "heridas graves")):
                core.append("Morellonomicón")
                reasons.append("habilidad con impacto grupal/daño sostenido")
            elif mana >= 75.0:
                core.append("Báculo del Arcángel")
                reasons.append("combates prolongados con reserva alta de maná")
            else:
                core.append("Sombrero Mortífero de Rabadon")
                reasons.append("escalado directo de poder de habilidad")

        flex = ["Sombrero Mortífero de Rabadon", "Báculo del Arcángel", "Morellonomicón", "Diente de Nashor", "Lanza de Shojin"]

    elif role_key == "ADCarry":
        if not core:
            if aspd >= 0.75 or any(k in desc_l for k in ("ataque", "básico", "velocidad de ataque")):
                core.extend(["Espadafuria de Guinsoo", "Filo del Infinito"])
                reasons.append(f"velocidad de ataque ({aspd}) y ataques básicos")
            else:
                core.extend(["Filo del Infinito", "Último Suspiro"])
                reasons.append("daño físico y penetración/crítico")

            if any(k in desc_l for k in ("cur", "vida", "escudo")) or hp >= 800.0:
                core.append("Sanguinaria")
                reasons.append("supervivencia en línea trasera")
            else:
                core.append("Último Suspiro" if "Último Suspiro" not in core else "Filo de la Muerte")
                reasons.append("daño sostenido contra armadura")

        flex = ["Último Suspiro", "Sanguinaria", "Filo de la Muerte", "Huracán de Runaan", "Matagigantes"]

    elif role_key == "Tank":
        if not core:
            if hp >= 850.0 or any(k in desc_l for k in ("vida máxima", "cur", "escudo")):
                core.extend(["Armadura de Warmog", "Redención"])
                reasons.append(f"vida base ({int(hp)}) y aguante")
            else:
                core.extend(["Armadura de Warmog", "Gárgola"])
                reasons.append("resistencia mixta en primera línea")

            if armor >= 50.0:
                core.append("Cota de Espinas")
                reasons.append(f"armadura base ({int(armor)})")
            else:
                core.append("Garra de Dragón")
                reasons.append("defensa contra daño mágico")

        flex = ["Gárgola", "Cota de Espinas", "Garra de Dragón", "Redención", "Capa de Fuego Solar"]

    else:
        if not core:
            if role_key == "Assassin":
                core.extend(["Filo de la Noche", "Filo del Infinito", "Mano de la Justicia"])
                reasons.append("entrada segura y ráfaga sobre objetivos prioritarios")
            else:
                core.extend(["Valor del Titán", "Sanguinaria"])
                reasons.append(f"perfil cuerpo a cuerpo ({ROLE_LABELS[role_key]})")
                if any(k in desc_l for k in ("daño mágico", "poder de habilidad", "ap")):
                    core.append("Guantelete Deslumbrante")
                    reasons.append("componentes mágicos en su kit")
                else:
                    core.append("Calibrador de Sterak")
                    reasons.append("aguante en intercambios prolongados")

        flex = ["Mano de la Justicia", "Filo de la Noche", "Calibrador de Sterak", "Valor del Titán", "Sanguinaria"]

    unique_core: list[str] = []
    for item in core:
        if item not in unique_core:
            unique_core.append(item)
    for item in flex:
        if len(unique_core) >= 3:
            break
        if item not in unique_core:
            unique_core.append(item)

    unique_flex = [item for item in flex if item not in unique_core][:3]
    reason_text = ", ".join(reasons) if reasons else ROLE_LABELS[role_key]
    return unique_core[:3], unique_flex, reason_text


def build_corpus_documents() -> list[tuple[str, str]]:
    """Construye en memoria 6 documentos Markdown del set actual de TFT con builds core por campeón."""
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(CDRAGON_TFT_URL)
        resp.raise_for_status()
        payload = resp.json()

    sets_dict = payload.get("sets") or {}
    numeric_sets = sorted(
        [
            (int(k), v)
            for k, v in sets_dict.items()
            if str(k).isdigit() and isinstance(v, dict) and v.get("champions")
        ],
        key=lambda x: x[0],
    )
    if not numeric_sets:
        raise RuntimeError("No se encontraron sets con campeones en el JSON.")

    set_num, active_set = numeric_sets[-1]
    set_name = _safe_str(active_set.get("name"), f"Set {set_num}")

    raw_champs = active_set.get("champions") or []
    champions = [
        c
        for c in raw_champs
        if isinstance(c, dict)
        and _safe_str(c.get("name"))
        and isinstance(c.get("traits"), list)
        and len(c.get("traits")) > 0
        and 1 <= _safe_int(c.get("cost"), 0) <= 5
    ]

    traits = [
        t
        for t in (active_set.get("traits") or [])
        if isinstance(t, dict) and _safe_str(t.get("name"))
    ]

    trait_to_champs: dict[str, list[str]] = {}
    low_cost_lines = [
        f"# Campeones de Coste Bajo/Medio — {set_name} (Set {set_num})",
        "Campeones de coste 1 a 3 para juego temprano, transiciones y composiciones reroll.",
        "",
    ]
    high_cost_lines = [
        f"# Campeones de Coste Alto — {set_name} (Set {set_num})",
        "Campeones de coste 4 y 5 para juego tardío, nivel 8/9 y carries principales.",
        "",
    ]
    build_lines = [
        f"# Ítems Core y Builds por Campeón — {set_name} (Set {set_num})",
        "Ítems core y opciones flexibles calculadas según el rol, estadísticas y habilidad de cada campeón.",
        "",
    ]

    sorted_champs = sorted(
        champions,
        key=lambda x: (_safe_int(x.get("cost"), 99), _safe_str(x.get("name")).lower()),
    )

    for champ in sorted_champs:
        name = _safe_str(champ.get("name"), "Desconocido")
        cost = _safe_int(champ.get("cost"), 0)
        champ_traits = [_safe_str(t) for t in (champ.get("traits") or []) if _safe_str(t)]
        ability = champ.get("ability") or {}
        ab_name = _safe_str(ability.get("name"), "Habilidad")
        ab_desc = _clean_html(ability.get("desc"))
        stats = champ.get("stats") or {}

        for t in champ_traits:
            trait_to_champs.setdefault(t, []).append(f"{name} (Coste {cost})")

        entry = [
            f"## {name} (Coste {cost})",
            f"- **Sinergias:** {', '.join(champ_traits)}",
            f"- **Estadísticas:** Vida {_safe_str(stats.get('hp'), '-')} | Alcance {_safe_str(stats.get('range'), '-')}",
            f"- **Habilidad ({ab_name}):** {ab_desc}",
            "",
        ]
        if cost <= 3:
            low_cost_lines.extend(entry)
        else:
            high_cost_lines.extend(entry)

        role_key = _infer_role_key(champ)
        core_items, flex_items, reason_text = _compute_champion_core_build(champ, ab_desc)
        build_lines.extend([
            f"## Build core para {name} (Coste {cost})",
            f"- **Rol:** {ROLE_LABELS[role_key]}",
            f"- **Sinergias:** {', '.join(champ_traits)}",
            f"- **Ítems core:** {', '.join(core_items)}",
            f"- **Objetos flexibles:** {', '.join(flex_items)}",
            f"- **Criterio de selección:** {reason_text}",
            "",
        ])

    comp_lines = [
        f"# Sinergias y Composiciones — {set_name} (Set {set_num})",
        "Rasgos activos, umbrales y unidades asociadas a cada composición.",
        "",
    ]
    for trait in sorted(traits, key=lambda x: _safe_str(x.get("name")).lower()):
        t_name = _safe_str(trait.get("name"))
        members = trait_to_champs.get(t_name, [])
        if not members:
            continue
        effects = trait.get("effects") or []
        breakpoints = "/".join(
            str(_safe_int(e.get("minUnits")))
            for e in effects
            if isinstance(e, dict) and _safe_int(e.get("minUnits"), 0) > 0
        )
        comp_lines.extend([
            f"## Composición y Sinergia: {t_name}",
            f"- **Umbrales:** {breakpoints or 'Único'}",
            f"- **Efecto:** {_clean_html(trait.get('desc'))}",
            f"- **Campeones:** {', '.join(members)}",
            "",
        ])

    seen_items: set[str] = set()
    item_lines = [
        "# Objetos y Artefactos de TFT",
        "Descripciones oficiales de objetos y artefactos en combate.",
        "",
    ]
    raw_items = [
        it
        for it in (payload.get("items") or [])
        if isinstance(it, dict) and _safe_str(it.get("name"))
    ]
    for it in sorted(raw_items, key=lambda x: _safe_str(x.get("name")).lower()):
        i_name = _safe_str(it.get("name"))
        i_desc = _clean_html(it.get("desc"))
        if not i_name or i_name in seen_items or len(i_desc) < 12:
            continue
        seen_items.add(i_name)
        item_lines.extend([
            f"## Objeto / Artefacto: {i_name}",
            f"- **Efecto:** {i_desc}",
            "",
        ])

    guide_lines = [
        "# Guía Táctica de Armado y Composiciones",
        "Criterios para combinar ítems core, objetos flexibles, sinergias y líneas frontales en TFT.",
        "",
        "## Selección de Carries y Línea Frontal",
        "- Prioriza los ítems core del carry principal y completa con objetos flexibles según la partida.",
        "- Ajusta el ritmo de subida de nivel o rolleo según el coste del carry y las sinergias activas.",
        "",
    ]

    return [
        ("01_campeones_coste_1_a_3.md", "\n".join(low_cost_lines)),
        ("02_campeones_coste_4_y_5.md", "\n".join(high_cost_lines)),
        ("03_sinergias_y_composiciones.md", "\n".join(comp_lines)),
        ("04_objetos_y_artefactos.md", "\n".join(item_lines)),
        ("05_guia_tactica_armado.md", "\n".join(guide_lines)),
        ("06_builds_recomendadas_campeones.md", "\n".join(build_lines)),
    ]