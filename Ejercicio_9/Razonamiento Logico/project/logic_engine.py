from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple
import yaml

ATOM_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\(([^()]*)\)$")
Subst = Dict[str, str]


@dataclass(frozen=True)
class Term:
    name: str
    is_var: bool

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Atom:
    pred: str
    args: Tuple[Term, ...]

    def __str__(self) -> str:
        inside = ", ".join(str(a) for a in self.args)
        return f"{self.pred}({inside})"


@dataclass(frozen=True)
class Rule:
    rule_id: str
    premises: Tuple[Atom, ...]
    conclusion: Atom


def parse_atom(text: str) -> Atom:
    s = text.strip()
    m = ATOM_RE.match(s)
    if not m:
        raise ValueError(f"Átomo inválido: {text!r}")
    pred = m.group(1)
    raw_args = [a.strip() for a in m.group(2).split(",") if a.strip()]
    terms: List[Term] = []
    for arg in raw_args:
        is_var = arg[0].islower()
        terms.append(Term(name=arg, is_var=is_var))
    return Atom(pred=pred, args=tuple(terms))


def load_kb(path: str) -> Tuple[List[Atom], List[Rule]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    facts = [parse_atom(item) for item in data.get("facts", [])]
    rules: List[Rule] = []
    for r in data.get("rules", []):
        rule_id = str(r.get("id") or r.get("name")).strip()
        raw_if = r.get("if") if r.get("if") is not None else r.get("premises", [])
        raw_then = r.get("then") if r.get("then") is not None else r.get("conclusion")
        rules.append(
            Rule(
                rule_id=rule_id,
                premises=tuple(parse_atom(p) for p in raw_if),
                conclusion=parse_atom(raw_then),
            )
        )
    return facts, rules


def apply_subst(atom: Atom, subst: Subst) -> Atom:
    new_args: List[Term] = []
    for t in atom.args:
        if t.is_var and t.name in subst:
            val = subst[t.name]
            new_args.append(Term(name=val, is_var=val[0].islower()))
        else:
            new_args.append(t)
    return Atom(pred=atom.pred, args=tuple(new_args))


def unify(x: Term | Atom, y: Term | Atom, subst: Subst) -> Optional[Subst]:
    if subst is None:
        return None
    if isinstance(x, Term) and isinstance(y, Term):
        if x == y:
            return dict(subst)
        if x.is_var:
            if x.name in subst:
                return unify(Term(subst[x.name], subst[x.name][0].islower()), y, subst)
            new_s = dict(subst)
            new_s[x.name] = y.name
            return new_s
        if y.is_var:
            return unify(y, x, subst)
        return None

    if isinstance(x, Atom) and isinstance(y, Atom):
        if x.pred != y.pred or len(x.args) != len(y.args):
            return None
        cur = dict(subst)
        for a, b in zip(x.args, y.args):
            cur = unify(a, b, cur)
            if cur is None:
                return None
        return cur

    return None


def standardize_rule(rule: Rule, counter: int) -> Rule:
    mapping: Dict[str, str] = {}

    def rename_atom(atom: Atom) -> Atom:
        new_terms = []
        for t in atom.args:
            if t.is_var:
                if t.name not in mapping:
                    mapping[t.name] = f"{t.name}_{counter}"
                new_terms.append(Term(name=mapping[t.name], is_var=True))
            else:
                new_terms.append(t)
        return Atom(pred=atom.pred, args=tuple(new_terms))

    return Rule(
        rule_id=rule.rule_id,
        premises=tuple(rename_atom(p) for p in rule.premises),
        conclusion=rename_atom(rule.conclusion),
    )


def _match_premises(
    premises: Tuple[Atom, ...],
    idx: int,
    facts: List[Atom],
    subst: Subst,
) -> List[Subst]:
    if idx == len(premises):
        return [subst]

    goal_p = apply_subst(premises[idx], subst)
    results: List[Subst] = []
    for fact in facts:
        if fact.pred != goal_p.pred or len(fact.args) != len(goal_p.args):
            continue
        merged = unify(goal_p, fact, subst)
        if merged is not None:
            results.extend(_match_premises(premises, idx + 1, facts, merged))
    return results


def forward_chaining(
    initial_facts: List[Atom], rules: List[Rule], query: Atom
) -> Tuple[bool, List[Atom], List[str]]:
    facts = list(initial_facts)
    known_set = set(facts)
    new_atoms: List[Atom] = []
    trace: List[str] = []
    step_counter = 0
    round_num = 0

    while True:
        round_num += 1
        facts_snapshot = list(facts)
        added_this_round: List[Atom] = []

        for rule in rules:
            step_counter += 1
            std_rule = standardize_rule(rule, step_counter)
            substitutions = _match_premises(std_rule.premises, 0, facts_snapshot, {})
            for s in substitutions:
                derived = apply_subst(std_rule.conclusion, s)
                if derived not in known_set:
                    known_set.add(derived)
                    facts.append(derived)
                    new_atoms.append(derived)
                    added_this_round.append(derived)
                    trace.append(
                        f"Ronda {round_num} | Dispara {rule.rule_id} -> nuevo hecho: {derived}"
                    )

        if not added_this_round:
            trace.append(
                f"Ronda {round_num} | Sin hechos nuevos; termina encadenamiento hacia adelante."
            )
            break

    proved = any(unify(query, f, {}) is not None for f in facts)
    return proved, new_atoms, trace


def backward_chaining(
    facts: List[Atom], rules: List[Rule], query: Atom
) -> Tuple[bool, List[str]]:
    trace: List[str] = []
    step_counter = 0

    def bc_or(goal: Atom, subst: Subst, stack: List[Atom]) -> List[Subst]:
        nonlocal step_counter
        cur_goal = apply_subst(goal, subst)

        if cur_goal in stack:
            trace.append(f"Ciclo detectado en meta {cur_goal}; se corta rama.")
            return []

        next_stack = stack + [cur_goal]

        # 1. Primero hechos en el orden de la base
        for fact in facts:
            if fact.pred != cur_goal.pred or len(fact.args) != len(cur_goal.args):
                continue
            unified = unify(cur_goal, fact, subst)
            if unified is not None:
                trace.append(f"Meta {cur_goal} satisfecha por hecho {fact}")
                return [unified]

        # 2. Después reglas en el orden de la tabla
        for rule in rules:
            step_counter += 1
            std_rule = standardize_rule(rule, step_counter)
            head_unified = unify(cur_goal, std_rule.conclusion, subst)
            if head_unified is not None:
                trace.append(f"Meta {cur_goal} prueba regla {rule.rule_id}")
                rule_sols = bc_and(std_rule.premises, head_unified, next_stack)
                if rule_sols:
                    trace.append(f"Regla {rule.rule_id} tuvo éxito para {cur_goal}")
                    return rule_sols
                trace.append(f"Regla {rule.rule_id} falló para {cur_goal}")

        trace.append(f"Meta {cur_goal} no pudo probarse.")
        return []

    def bc_and(
        premises: Tuple[Atom, ...], subst: Subst, stack: List[Atom]
    ) -> List[Subst]:
        if not premises:
            return [subst]
        first, rest = premises[0], premises[1:]
        first_sols = bc_or(first, subst, stack)
        for s in first_sols:
            rest_sols = bc_and(rest, s, stack)
            if rest_sols:
                return rest_sols
        return []

    sols = bc_or(query, {}, [])
    return len(sols) > 0, trace