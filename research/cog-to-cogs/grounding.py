"""Count evidence and whole-answer verification for the opt-in experiment.

No model, corpus, case key, score or previous reply is available here. Reject
unconsumed text. Distinguish evidence that says a quantity is unknown from
evidence outside the language we can read.
"""
from dataclasses import dataclass
import re


NUMBER = r"(?:0|[1-9][0-9]{0,5})"
WORD = r"[a-z]{1,32}"
UNKNOWN, CONFLICT = "unknown", "conflict"
SMALL = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
RESERVED = set(SMALL + ("all any both each either every few fewer many more most neither no "
                        "none not only other remaining some total unknown".split()))


@dataclass(frozen=True)
class Request:
    name: str
    unit: str
    slots: tuple


@dataclass(frozen=True)
class Proof:
    request: Request
    rule: str
    total: object                 # integer, unknown, conflict or outside scope (None)
    groups: tuple = ()            # sorted (label, value) pairs
    overlap: int = None

    def values(self):
        result = dict(self.groups)
        if self.total is not None:
            result["total"] = self.total
        return result


def request(question):
    if not question.isascii() or len(question) > 512:
        return None
    m = re.fullmatch(rf"how many (?:({WORD}) )?({WORD}s) does the ({WORD}) have(.*)\?",
                     question.lower())
    if not m:
        return None
    label, unit, name, tail = m.groups()
    if not tail:
        slots = (label or "total",)
    elif label and tail == f", and how many {unit} are there in all":
        slots = ("total", label)
    else:
        second = re.fullmatch(rf", and how many are ({WORD})", tail)
        if label or not second:
            return None
        label = second[1]
        slots = ("total", label)
    if label in RESERVED or label in (unit, name) or unit == name:
        return None
    return Request(name, unit, slots)


def _lines(doc, q):
    if not doc.isascii() or len(doc) > 8192 or not doc.strip().endswith("."):
        return None
    lines = []
    for s in doc.strip().lower()[:-1].split("."):
        s = " ".join(s.split())
        if not s:
            return None
        extra = re.fullmatch(rf"the inventory lists {NUMBER} ({WORD})", s)
        if extra and extra[1] not in (q.unit, q.unit[:-1]) and extra[1] not in RESERVED:
            continue
        lines.append(s)
    return lines


def _counts(q, sentence):
    item = rf"({NUMBER}|some) ({WORD}) {q.unit}"
    m = re.fullmatch(rf"the {q.name} (?:also )?(?:has|holds|contains) {item}(?: and {item})?",
                     sentence)
    if not m:
        m = re.fullmatch(rf"the {q.name} combines {item} with {item}", sentence)
    if not m:
        return None
    groups = {}
    for num, label in (m.groups()[:2], m.groups()[2:]):
        if not label:
            continue
        if label in RESERVED or label in groups or label in (q.unit, q.name):
            return None
        groups[label] = UNKNOWN if num == "some" else int(num)
    return groups


def _report(q, sentences):
    """One complete report; never combine group membership across reports."""
    if not sentences:
        return None
    if len(sentences) == 1:
        m = re.fullmatch(rf"the {q.name} has ({NUMBER}) {q.unit} in total", sentences[0])
        if m:
            return Proof(q, "direct", int(m[1]))
        m = re.fullmatch(rf"exactly ({NUMBER}) of the ({NUMBER}) {q.unit} at the {q.name}"
                         rf" are (not )?({WORD})", sentences[0])
        if m and int(m[1]) <= int(m[2]) and m[4] not in RESERVED and m[4] not in (q.unit, q.name):
            n, total = int(m[1]), int(m[2])
            return Proof(q, "complement" if m[3] else "subset", total,
                         ((m[4], total-n if m[3] else n),))
        return None

    groups = {}
    cover = overlap = None
    for s in sentences:
        terms = _counts(q, s)
        if terms:
            if groups.keys() & terms.keys():
                return None
            groups.update(terms)
            continue
        m = re.fullmatch(rf"the ({WORD}) and ({WORD}) groups account for everything"
                         rf" of this kind at the {q.name}", s)
        if m and cover is None:
            cover = {m[1], m[2]}
            continue
        if overlap is not None:
            return None
        m = re.fullmatch(rf"exactly ({NUMBER}) belong to both groups", s)
        if m:
            overlap = int(m[1])
        elif s in ("none belong to both groups", "the groups do not overlap"):
            overlap = 0
        elif s == "the number belonging to both groups is unknown":
            overlap = UNKNOWN
        else:
            return None
    if len(groups) != 2 or cover != groups.keys() or overlap is None:
        return None
    values = groups.values()
    if overlap != UNKNOWN and any(isinstance(n, int) and n < overlap for n in values):
        return None
    if overlap == UNKNOWN and 0 in values:
        return None
    if UNKNOWN in values or overlap == UNKNOWN:
        return Proof(q, "incomplete", UNKNOWN, tuple(sorted(groups.items())),
                     None if overlap == UNKNOWN else overlap)
    return Proof(q, "union", sum(values)-overlap, tuple(sorted(groups.items())), overlap)


def _revision(q, old, new):
    # The correction, its subject and its replacement must be in one source.
    if len(new) != 2 or not new[0].startswith("correction"):
        return None
    previous = _report(q, old)
    counts = dict(previous.groups) if previous else (_counts(q, old[0]) if len(old) == 1 else None)
    if not counts or len(counts) != 2:
        return None
    if new[0] == "correction: the previous counts are obsolete":
        m = re.fullmatch(rf"the {q.name} now has ({NUMBER}) {q.unit}", new[1])
        return Proof(q, "revision", int(m[1])) if m else None
    if new[0] != f"correction for the {q.name}: both counts are obsolete":
        return None
    m = re.fullmatch(rf"the final total is ({NUMBER}), including ({NUMBER}) that are ({WORD})", new[1])
    if not m or m[3] not in counts or int(m[2]) > int(m[1]):
        return None
    # Discard *both* obsolete counts, including any old disjointness assumption.
    return Proof(q, "revision", int(m[1]), ((m[3], int(m[2])),))


def _merge(a, b):
    if a == b:
        return a
    # Unknowns, or different scopes, need more than a numeric comparison.
    if not isinstance(a, int) or not isinstance(b, int):
        return None
    return CONFLICT


def _subgroups(q, sentences):
    """Bare membership gives subgroup sizes without entailing a union size."""
    if "total" in q.slots:
        return None
    groups = {}
    for line in sentences:
        terms = _counts(q, line)
        if not terms or terms.keys() & groups.keys():
            return None
        groups.update(terms)
    if groups:
        return Proof(q, "subgroups", None, tuple(sorted(groups.items())))


def derive(question, docs):
    q = request(question)
    if not q or len(docs) != 2:
        return None
    left, right = (_lines(d, q) for d in docs)
    if left is None or right is None:
        return None
    proof = _revision(q, left, right) or _revision(q, right, left)
    if proof is None:
        a, b = _report(q, left), _report(q, right)
        if a and b:
            x, y = a.values(), b.values()
            if x.keys() != y.keys():
                return None
            merged = {k: _merge(x[k], y[k]) for k in x}
            if None in merged.values():
                return None
            proof = Proof(q, "reports", merged.pop("total"), tuple(sorted(merged.items())))
        elif (a and right) or (b and left):
            return None
        else:
            proof = a or b or _report(q, left + right) or _subgroups(q, left + right)
    if not proof or not set(q.slots) <= proof.values().keys():
        return None
    return proof


def render(proof):
    """Supply exactly the requested facts; use no information from the draft."""
    q = proof.request
    sentences = []
    for key in q.slots:
        n = proof.values()[key]
        label = "" if key == "total" else key + " "
        noun = label + q.unit
        if n == CONFLICT:
            sentences.append(f"The reports conflict on the number of {noun}.")
        elif n == UNKNOWN:
            sentences.append(f"The number of {noun} is unknown.")
        elif key == "total":
            sentences.append(f"The {q.name.capitalize()} has {n} {q.unit} in total.")
        else:
            sentences.append(f"The {q.name.capitalize()} has {n} {noun}.")
    return " ".join(sentences)


def _number(n):
    return f"(?:{n}|{SMALL[n]})" if n < len(SMALL) else str(n)


def _clauses(proof):
    """Produce complete, supported clause patterns with the facts they state."""
    q = proof.request
    head = rf"the {q.name} (?:has|contains)"
    for key, n in proof.values().items():
        noun = q.unit if key == "total" else f"{key} {q.unit}"
        if n == CONFLICT:
            yield f"the reports conflict on the number of {noun}", {key}
            if q.slots == ("total",) and key == "total":
                yield "the reports conflict", {key}
        elif n == UNKNOWN:
            yield rf"the (?:total )?number of {noun} is unknown", {key}
            if q.slots == ("total",) and key == "total":
                yield "there is insufficient information", {key}
        elif key == "total":
            yield rf"{head} {_number(n)} {noun}(?: in total)?", {key}
            if proof.rule == "revision":
                yield rf"the {q.name} now has {_number(n)} {noun}", {key}
            yield rf"the total number of {noun} is {_number(n)}(?: {noun})?", {key}
            yield rf"in total, there are {_number(n)} {noun}", {key}
        else:
            yield rf"{head} {_number(n)} {noun}", {key}
            yield rf"the number of {noun} is {_number(n)}", {key}
            if isinstance(proof.total, int):
                yield (rf"{head} {_number(proof.total)} {q.unit}(?: in total)?, including "
                       rf"{_number(n)} {key} (?:{q.unit}|ones)"), {key, "total"}
    if len(proof.groups) != 2 or not all(isinstance(n, int) for _, n in proof.groups):
        return
    unit, total = q.unit, proof.total
    for (a, x), (b, y) in (proof.groups, proof.groups[::-1]):
        labels = {a, b}
        both = rf"{x} {a} {unit} and {y} {b} {unit}"
        yield f"{head} {both}", labels
        if proof.rule != "union":
            continue
        if proof.overlap:
            equation = rf"{x} \+ {y} - {proof.overlap} = {total}"
        else:
            equation = rf"{x} \+ {y} = {total}"
            pair = rf"{x} {a} {unit} (?:and|plus) {y} {b} {unit}"
            yield rf"{head} {pair}, totaling {total} {unit}", labels | {"total"}
            yield (rf"{head} {x} {a} {unit} \+ {y} {b} {unit} = {total} {unit}"
                   rf"(?: in total)?"), labels | {"total"}
            yield (rf"{head} {total} {unit}(?: in total)? "
                   rf"\({x} {a} \+ {y} {b}\)"), labels | {"total"}
        yield rf"(?:{head} )?{equation} {unit}", {"total"}
        yield (rf"(?:total {unit} = |the total number of {unit} is )"
               rf"{equation}(?: {unit})?"), {"total"}


def accepts(proof, text):
    """A single unmatched clause vetoes the entire answer, including extras."""
    if not proof or not text.isascii() or len(text) > 4096 or not text.strip().endswith("."):
        return False
    patterns = list(_clauses(proof))
    stated, previous = set(), set()
    for part in text.strip().lower()[:-1].split("."):
        sentence = " ".join(part.split())
        options = patterns.copy()
        if stated and sentence.startswith("therefore, "):
            sentence = sentence[len("therefore, "):]
        if previous == {"total"} and isinstance(proof.total, int):
            for label, n in proof.groups:
                if isinstance(n, int):
                    options.append((rf"(?:out )?of these, {_number(n)} are {label}"
                                    rf"(?: {proof.request.unit})?", {label}))
        if proof.rule == "union" and not proof.overlap:
            a, b = dict(proof.groups)
            if previous == {a, b}:
                options.append((rf"together, they (?:total|make) {proof.total} {proof.request.unit}",
                                {"total"}))
            if {a, b} <= stated:
                sentence = re.sub(rf"^since (?:none belong to both groups|the (?:{a} and {b}|"
                                  rf"{b} and {a}) groups do not overlap), ", "", sentence)
        for pattern, keys in options:
            if re.fullmatch(pattern, sentence):
                stated.update(keys)
                previous = keys
                break
        else:
            return False
    return set(proof.request.slots) <= stated


def resolve(question, docs, draft):
    proof = derive(question, docs)
    if not proof:
        return "defer", draft
    if accepts(proof, draft):
        return "keep", draft
    answer = render(proof)
    if not accepts(proof, answer):
        raise ValueError("Unverifiable rendering")
    return "repair", answer
