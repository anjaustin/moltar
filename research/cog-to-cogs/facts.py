"""Experimental count verifier. Inputs: a question, retrieved text and a prefix."""
from collections import defaultdict
from dataclasses import dataclass
import re


@dataclass
class Evidence:
    name: str
    unit: str
    requested: tuple
    groups: dict
    total: int = None
    operation: tuple = None
    uncertainty: str = None


def parse(question, docs):
    """Small English grammar for this study. Defer on unfamiliar evidence."""
    q = re.fullmatch(r"how many (?:(\w+) )?(\w+s) does the (\w+) have(.*)\?", question.lower())
    if not q or len(docs) != 2:
        return None
    label, unit, name, tail = q.groups()
    second = re.fullmatch(r", and how many are (\w+)", tail)
    if second and not label:
        label = second[1]
        requested = ("total", label)
    elif label and tail == f", and how many {unit} are there in all":
        requested = ("total", label)
    elif not tail or (not label and tail == " after tuesday's removal"):
        requested = (label or "total",)
    else:
        return None

    sentences = [s.strip().lower() for d in docs for s in d.split(".") if s.strip()]
    sources = [s for s in sentences if re.search(rf"\b{unit}\b", s)]
    if not sources or any(not re.search(rf"\bthe {name}\b", s) for s in sources):
        return None
    result = Evidence(name, unit, requested, {})
    if "correction: the previous counts are obsolete" in sentences:
        current = [m[1] for s in sources if (m := re.fullmatch(rf"the {name} now has (\d+) {unit}", s))]
        if label or len(current) != 1:
            return None
        result.total = int(current[0])
        return result
    if tail.startswith(" after"):
        before = [int(m[1]) for s in sources if (m := re.fullmatch(rf"on monday the {name} had (\d+) {unit}", s))]
        removed = [int(m[1]) for s in sources if (m := re.fullmatch(
            rf"on tuesday (\d+) {unit} were removed from the {name}", s))]
        if len(sources) != 2 or len(before) != 1 or len(removed) != 1:
            return None
        result.operation = (before[0], "-", removed[0])
        return result
    totals = [int(m[1]) for s in sources if (m := re.fullmatch(rf"the {name} has (\d+) {unit} in total", s))]
    if totals:
        if label or len(totals) != len(sources):
            return None
        if len(set(totals)) > 1:
            result.uncertainty = "conflict"
        else:
            result.total = totals[0]
        return result

    # Read each labelled quantity independently of passage order. Require
    # affirmative subject-level claims; an unrecognised source vetoes a stop.
    group = rf"(\d+|some) (\w+) {unit}"
    for s in sources:
        m = re.fullmatch(rf"the {name} (?:combines|has|also has|holds only) (.+)", s)
        if not m:
            return None
        for term in re.split(r" (?:with|and) ", m[1]):
            g = re.fullmatch(group, term)
            if not g:
                if (" holds only " in s and re.fullmatch(r"\d+ \w+s", term)
                        and not term.endswith(" " + unit)):
                    continue
                return None
            if g[2] in result.groups:
                return None
            result.groups[g[2]] = None if g[1] == "some" else int(g[1])
    if label and label not in result.groups:
        return None
    amounts = list(result.groups.values())
    if len(amounts) == 1 and len(sources) == 1 and " holds only " in sources[0]:
        result.total = amounts[0]
    elif len(amounts) == 2:
        if None in amounts:
            result.uncertainty = "missing"
        else:
            result.operation = (amounts[0], "+", amounts[1])
    else:
        return None
    return result


def claims(source, text):
    """Associate numbers with a total or label. Keep earlier assertions."""
    unit = source.unit
    text = text.lower()
    seen = defaultdict(set)
    used = set()
    operators = set()
    equations = []
    for label in source.groups:
        for pattern in (rf"\b(\d+) (?:of (?:them|these) )?(?:are )?{label}\b",
                        rf"\b{label} {unit} (?:is|are|equals) (\d+)\b"):
            for m in re.finditer(pattern, text):
                seen[label].add(int(m[1]))
                used.add(m.start(1))
    # A bare result of a complete addition/subtraction can supply the
    # total even if the unit is omitted after the equals sign.
    labels = "|".join(source.groups)
    operand = rf"(\d+)(?: (?:(?:{labels}) )?{unit})?"
    equation = rf"\b{operand}\s*([+-])\s*{operand}\s*=\s*(\d+)\b"
    for m in re.finditer(equation, text):
        equations.append((int(m[1]), m[2], int(m[3]), int(m[4])))
        used.update(m.start(j) for j in (1, 3, 4))
        operators.update((m.start(2), text.index("=", m.start(3), m.start(4))))
        seen["total"].add(int(m[4]))
    for m in re.finditer(r"\b\d+\b", text):
        if m.start() in used:
            continue
        right = text[m.end():]
        left = text[:m.start()]
        if source.operation and source.operation[1] == "-" and (
                re.match(rf" {unit} (?:on monday|were removed)", right)
                or re.search(r"on monday[^.!?]*had $|removal of $", left)):
            # A premise about Monday is not a claim about Tuesday.
            removed = right.startswith(f" {unit} were removed") or left.endswith("removal of ")
            expected = source.operation[2 if removed else 0]
            if int(m[0]) == expected:
                used.add(m.start())
            continue
        if (re.match(rf" (?:{unit}|in total)\b", right)
                or re.search(rf"\b(?:total(?: number of {unit})? is|totaling) $", left)):
            seen["total"].add(int(m[0]))
            used.add(m.start())
    unknown = any(m.start() not in used for m in re.finditer(r"\d+", text))
    unknown |= any(m.start() not in operators for m in re.finditer(r"[+*/=-]", text))
    return seen, equations, unknown


def assess(question, docs, prefix):
    """Compare coverage with checking the arithmetic on the same claims.

    S = supported, M = missing, C = contradicted. The coverage rule can
    stop on an asserted sum without consulting the derived result.
    """
    source = parse(question, docs)
    if source is None:
        return dict(states={}, coverage=False, checked=False, veto="unparsed")
    seen, equations, unknown = claims(source, prefix)
    expected = {**source.groups, "total": source.total}
    text = prefix.lower()
    qualifications = {
        "missing": r"\b(?:unknown|unspecified|not (?:given|specified|enough)|insufficient|cannot (?:be )?determin\w*)\b",
        "conflict": r"\b(?:conflict\w*|contradict\w*|disagree\w*|inconsistent)\b",
    }
    qualified = source.uncertainty and re.search(qualifications[source.uncertainty], text)
    stated = set(seen)
    if qualified:
        stated.add("total")
    veto = []
    if unknown:
        veto.append("unbound")
    if any(len(values) != 1 for values in seen.values()):
        veto.append("inconsistent")
    for key, values in seen.items():
        if key == "total" and source.operation:
            continue
        if values != {expected[key]}:
            veto.append("source")
    if equations and not source.operation:
        veto.append("operation")
    coverage = not veto and all(k in stated for k in source.requested)

    # This is the only arithmetic step. No computed quantity reaches the prompt.
    if source.operation:
        a, op, b = source.operation
        total = a+b if op == "+" else a-b
        expected["total"] = total
        if "total" in seen and seen["total"] != {total}:
            veto.append("result")
        for x, symbol, y, z in equations:
            if (symbol != op or z != total or
                    ((x, y) != (a, b) and not (op == "+" and (x, y) == (b, a)))):
                veto.append("equation")
    states = {}
    for k in source.requested:
        if k not in stated:
            states[k] = "M"
        elif k == "total" and qualified and k not in seen:
            states[k] = "S"
        else:
            states[k] = "S" if seen.get(k) == {expected[k]} else "C"
    return dict(states=states, coverage=coverage, checked=coverage and not veto,
                veto=",".join(sorted(set(veto))))
