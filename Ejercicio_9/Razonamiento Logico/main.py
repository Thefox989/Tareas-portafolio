from pathlib import Path
from logic_engine import backward_chaining, forward_chaining, load_kb, parse_atom


def run_queries(facts, rules, queries) -> None:
    for q_str in queries:
        query = parse_atom(q_str)
        print("=" * 65)
        print(f"CONSULTA: {query}")

        fc_ok, new_atoms, fc_trace = forward_chaining(facts, rules, query)
        print(f"\n[Hacia adelante] ¿Probada? {'Sí' if fc_ok else 'No'}")
        print("Átomos nuevos en orden:", [str(a) for a in new_atoms])
        for line in fc_trace:
            print("  -", line)

        bc_ok, bc_trace = backward_chaining(facts, rules, query)
        print(f"\n[Hacia atrás] ¿Probada? {'Sí' if bc_ok else 'No'}")
        for line in bc_trace:
            print("  -", line)


def main() -> None:
    kb_path = Path(__file__).with_name("kb_biblioteca.yaml")
    facts, rules = load_kb(str(kb_path))
    queries = ["AccesoNoche(Ana)", "AccesoNoche(Luis)", "AccesoNoche(Marta)"]

    run_queries(facts, rules, queries)

    print("\n" + "#" * 65)
    print("COMPROBACIÓN ADICIONAL: Añadiendo TieneCredencial(Luis)")
    print("#" * 65)
    facts_plus_luis = facts + [parse_atom("TieneCredencial(Luis)")]
    run_queries(facts_plus_luis, rules, ["AccesoNoche(Luis)"])


if __name__ == "__main__":
    main()