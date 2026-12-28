"""Local departure decisions. The runtime never imports the experiment or its keys."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
import re
from typing import Optional, Tuple


# Digest of the ordered BF16 parameter hashes, distinct from the checkpoint file hash.
BASE = "23455d23931d33b8484236ebce4623d155a39480bb0a66d9578ed666b6b474c1"
SCHEMA = "moltar-departure-1"
CAPACITY = 2048
K = 7
SUPPORT = 6
MIN_SIMILARITY = 0.50
CLOCK = re.compile(r"\b(?:[01][0-9]|2[0-3]):[0-5][0-9]\b")
BUS = re.compile("[0-9]{3,4}")
# Syntax boundary only. No associated answer, operator, family or direction tag.
UPDATES = frozenset((
    "had # replaced by #",
    "has been rescheduled from # to #",
    "has been rescheduled to # from #",
    "has changed its departure from # to #",
    "has changed its departure to # from #",
    "is due at # and no longer at #",
    "is no longer due at # but at #",
    "moved from # to #",
    "moved to # from #",
    "now leaves at # and previously left at #",
    "originally left at # and currently leaves at #",
    "currently leaves at # and originally left at #",
    "previously left at # and now leaves at #",
    "was due at # but will now leave at #",
    "will now leave at # but was due at #",
    "will use # in place of #",
))


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(compact(value).encode()).hexdigest()


@dataclass(frozen=True)
class Decision:
    status: str                       # TIME, UNKNOWN, CONFLICT or ABSTAIN
    reason: str
    sources: Tuple[int, ...] = ()     # one-based sentences
    time: Optional[str] = None
    votes: Tuple[int, ...] = ()
    neighbors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Revision:
    route: str
    body: str
    sentence: str
    line: int
    clocks: Tuple[str, str]           # order of mention, never sorted by value

    def prompts(self):
        question = f" When does bus {self.route} leave now? Answer only HH:MM."
        return (self.body + question, self.sentence + question)

    def options(self):
        return (sorted(set(CLOCK.findall(self.body))), sorted(self.clocks))


def inspect(route, evidence):
    """Require a complete, supported document before making even a negative claim."""
    invalid = Decision("ABSTAIN", "unsupported evidence")
    if not BUS.fullmatch(route) or not evidence.isascii() or len(evidence) > 1024:
        return invalid
    body = " ".join(evidence.split())
    if not body.endswith("."):
        return invalid
    lines = body[:-1].split(". ")
    if not 1 <= len(lines) <= 5:
        return invalid
    hits = []
    for n, line in enumerate(lines, 1):
        match = re.fullmatch(r"Bus ([0-9]{3,4}) ([a-z0-9: ]+)", line)
        if not match:
            return invalid
        key, clause = match.groups()
        pattern = CLOCK.sub("#", clause)
        if pattern != "leaves at #" and pattern not in UPDATES:
            return invalid
        if key == route:
            hits.append((n, tuple(CLOCK.findall(clause))))
    sources = tuple(n for n, _ in hits)
    if not hits:
        return Decision("UNKNOWN", "absent route", tuple(range(1, len(lines)+1)))
    if all(len(values) == 1 for _, values in hits):
        values = {v for _, (v,) in hits}
        if len(values) > 1:
            return Decision("CONFLICT", "incompatible reports", sources)
        return Decision("TIME", "literal report", sources, values.pop())
    if len(hits) != 1 or len(set(hits[0][1])) != 2:
        return Decision("ABSTAIN", "ambiguous update", sources)
    n, values = hits[0]
    return Revision(route, body, lines[n-1]+".", n, values)


@lru_cache(maxsize=4096)
def presence(text):
    """Mogwai-style normalized 3/4-gram presence, one 256-bit field per region."""
    normalized = " " + " ".join(re.findall("[a-z0-9]+", text.lower())) + " "
    bits = 0
    for size in (3, 4):
        for i in range(len(normalized)-size+1):
            h = 2166136261
            for c in normalized[i:i+size]:
                h = ((h ^ ord(c))*16777619) & 0xffffffff
            bits |= 1 << (h % 256)
    return bits


def structure(case):
    # Keep left, between and right separate even when they have identical words.
    parts = CLOCK.split(case.sentence.split(" ", 2)[2])
    return sum(presence(part) << (256*i) for i, part in enumerate(parts))


def ternary(delta):
    """Pack disjoint positive/negative planes of a 1,024-coordinate contrast."""
    if len(delta) != 1024 or not all(map(isfinite, delta)):
        raise ValueError("bad activation")
    threshold = 0.5 * sqrt(fsum(x*x for x in delta)/len(delta))
    if not threshold:
        raise ValueError("empty activation")
    return sum(1 << (i if x > 0 else i+1024) for i, x in enumerate(delta)
               if abs(x) > threshold)


def winner(scores, options):
    top = max(scores[t] for t in options)
    hits = [t for t in options if scores[t] == top]
    return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True)
class Trace:
    key: str
    group: str
    text: int
    state: int
    full: Optional[int]
    focus: Optional[int]

    def actions(self):
        # Slot 2 is an explicit decision to withhold. None is a tied ranking.
        return self.full, self.focus, 0, 1, 2


def observe(case, record):
    """Bind measured signals to this exact request. No grade enters this step."""
    key = digest(case.prompts())
    if record["key"] != key or len(record["scores"]) != 2:
        raise ValueError("wrong request")
    state = int(record["state"], 16)
    validate_bits(state)
    choices = []
    for options, scores in zip(case.options(), record["scores"]):
        if sorted(scores) != options or any(
                len(seq) != 4 or any(type(x) not in (int, float) or not isfinite(x) or x > 0
                                     for x in seq) for seq in scores.values()):
            raise ValueError("bad candidate scores")
        value = winner({t:fsum(seq) for t, seq in scores.items()}, case.clocks)
        choices.append(case.clocks.index(value) if value else None)
    return Trace(key, digest(sorted(case.clocks)), structure(case), state, *choices)


def validate_bits(state):
    if not 0 < state < 1 << 2048 or state & (state >> 1024):
        raise ValueError("invalid signed planes")


@dataclass(frozen=True)
class Lesson:
    trace: Trace
    slot: int

    @classmethod
    def verified(cls, case, record, answer):
        if not isinstance(case, Revision):
            raise ValueError("feedback requires one supported revision")
        if answer not in (*case.clocks, "ABSTAIN"):
            raise ValueError("verify one local clock or ABSTAIN")
        return cls(observe(case, record), (*case.clocks, "ABSTAIN").index(answer))


def count(bits):
    return bits.bit_count() if hasattr(int, "bit_count") else bin(bits).count("1")


@lru_cache(maxsize=8192)
def similarity(a, b):
    # Sørensen-Dice on active coordinates. Opposite signs never match.
    return 2*count(a & b)/(count(a)+count(b))


def nearest(query, lessons, channels="both"):
    if channels not in ("both", "text", "state"):
        raise ValueError("unknown channel")
    best = {}
    for item in lessons:
        t = item.trace
        if t.group == query.group:     # even if the roles or wording changed
            continue
        scores = []
        if channels != "state":
            scores.append(similarity(t.text, query.text))
        if channels != "text":
            scores.append(similarity(t.state, query.state))
        score = sum(scores) / len(scores)
        rank = (-score, t.key)
        if score >= MIN_SIMILARITY and (t.group not in best or rank < best[t.group][0]):
            best[t.group] = (rank, item)
    return [item for _, item in sorted(best.values(), key=lambda x:x[0])[:K]]


ACTIONS = ("full", "focus", "first", "second", "withhold")


def route(case, query, lessons, channels="both", positions_only=False):
    """Learn which action succeeds. No historical clock can be returned."""
    if query.key != digest(case.prompts()):
        raise ValueError("trace belongs to another request")
    neighbors = nearest(query, lessons, channels)
    votes = tuple(sum(t.trace.actions()[j] == t.slot for t in neighbors)
                  for j in range(len(ACTIONS)))
    trace = dict(sources=(case.line,), votes=votes,
                 neighbors=tuple(item.trace.key for item in neighbors))
    if len(neighbors) < K:
        return Decision("ABSTAIN", "insufficient experience", **trace)
    actions = query.actions()
    eligible = [i for i, slot in enumerate(actions)
                if slot is not None and (not positions_only or i >= 2)]
    high = max(votes[i] for i in eligible)
    if high < SUPPORT:
        return Decision("ABSTAIN", "weak support", **trace)
    best = [i for i in eligible if votes[i] == high]
    if len({actions[i] for i in best}) != 1:
        return Decision("ABSTAIN", "actions disagree", **trace)
    slot = actions[best[0]]
    if slot == 2:
        return Decision("ABSTAIN", "verified deferrals", **trace)
    return Decision("TIME", ACTIONS[best[0]], time=case.clocks[slot], **trace)


class Memory:
    """Bounded immutable snapshots. Feedback is explicit and never inferred from replies."""
    def __init__(self, lessons=()):
        self.lessons = tuple(lessons)
        if len(self.lessons) > CAPACITY:
            raise ValueError("experience limit reached")
        if len({x.trace.key for x in self.lessons}) != len(self.lessons):
            raise ValueError("duplicate or contradictory feedback")
        for item in self.lessons:
            trace = item.trace
            validate_bits(trace.state)
            if (not 0 < trace.text < 1 << 768 or
                    any(not re.fullmatch("[a-f0-9]{64}", s) for s in (trace.key, trace.group)) or
                    any(x is not None and (type(x) is not int or x not in (0, 1))
                        for x in (trace.full, trace.focus)) or
                    type(item.slot) is not int or item.slot not in (0, 1, 2)):
                raise ValueError("invalid lesson")

    def learn(self, case, record, answer):
        return Memory((*self.lessons, Lesson.verified(case, record, answer)))

    def decide(self, route_id, evidence, measure=None):
        case = inspect(route_id, evidence)
        if isinstance(case, Decision):
            return case
        if len(self.lessons) < K or measure is None:
            reason = "insufficient experience" if len(self.lessons) < K else "no model signals"
            return Decision("ABSTAIN", reason, (case.line,))
        return route(case, observe(case, measure(case)), self.lessons)

    def snapshot(self):
        rows = []
        for item in self.lessons:
            t = item.trace
            rows.append(dict(asdict(t), state=f"{t.state:0512x}", text=f"{t.text:0192x}",
                             slot=item.slot))
        return dict(schema=SCHEMA, base=BASE, lessons=rows, checksum=digest(rows))

    def save(self, path):
        with Path(path).open("x", encoding="ascii") as f:
            f.write(compact(self.snapshot())+"\n")

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as f:
            data = f.read(2**22+1)
        if len(data) > 2**22:
            raise ValueError("oversized memory")
        parsed = json.loads(data)
        lessons = []
        for row in parsed["lessons"]:
            t = Trace(row["key"], row["group"], int(row["text"], 16),
                      int(row["state"], 16), row["full"], row["focus"])
            lessons.append(Lesson(t, row["slot"]))
        memory = cls(lessons)
        if parsed != memory.snapshot():
            raise ValueError("incompatible or damaged memory")
        return memory
