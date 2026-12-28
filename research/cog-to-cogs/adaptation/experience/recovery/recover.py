"""P1. Resolve a narrow class of P0 deferrals by exchanging the two printed clocks."""
from dataclasses import dataclass
from math import fsum, isfinite
from pathlib import Path
import re
import sys
from typing import Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import engine as e

# Only the syntax is admitted here. No mapping to the current slot.
EXTRA = frozenset((
    "departs at # and no longer leaves at #",
    "has replaced # with #",
    "has shifted from # to #",
    "has shifted to # from #",
    "no longer leaves at # and departs at #",
    "now departs at # instead of #",
    "used to depart at # but now departs at #",
    "will use # as a replacement for #",
))
FORMS = EXTRA | e.UPDATES
PROBES = (
    ("9078", "20:50", "20:34"),
    ("1052", "13:39", "13:23"),
    ("6141", "14:08", "14:22"),
    ("7791", "07:48", "07:02"),
    ("2333", "22:06", "04:57"),
    ("6441", "09:44", "11:16"),
    ("8181", "00:20", "10:57"),
)
MIN_GAP = 0.5  # nats per presentation, averaged over both orders


def inspect(route, evidence):
    """Retain the P0 document checks. Admit one extra revision with literal distractors."""
    result = e.inspect(route, evidence)
    if (not isinstance(result, e.Decision) or result.reason != "unsupported evidence"
            or not e.BUS.fullmatch(route) or not evidence.isascii() or len(evidence) > 1024):
        return result
    body = " ".join(evidence.split())
    lines = body[:-1].split(". ")
    if not body.endswith(".") or not 1 <= len(lines) <= 5:
        return result
    found = None
    for index, line in enumerate(lines, 1):
        m = re.fullmatch(r"Bus ([0-9]{3,4}) ([a-z0-9: ]+)", line)
        if not m:
            return result
        bus, words = m.groups()
        pattern = e.CLOCK.sub("#", words)
        if bus != route and pattern == "leaves at #":
            continue
        clocks = tuple(e.CLOCK.findall(words))
        if bus != route or found or pattern not in EXTRA or len(set(clocks)) != 2:
            return result
        found = e.Revision(route, body, line+".", index, clocks)
    return found or result


def form(case):
    return e.CLOCK.sub("#", case.sentence[:-1].split(" ", 2)[2])


def synthetic(pattern, bus, left, right):
    if pattern not in FORMS or not e.BUS.fullmatch(bus) or left == right:
        raise ValueError("expected an admitted two-clock revision")
    if not all(e.CLOCK.fullmatch(t) for t in (left, right)):
        raise ValueError("invalid clock")
    line = f"Bus {bus} " + pattern.replace("#", left, 1).replace("#", right, 1) + "."
    return e.Revision(bus, line, line, 1, (left, right))


def exchanged(case):
    """Create the second question from this sentence alone."""
    a, b = case.clocks
    return synthetic(form(case), case.route, b, a)


def local(case, scores):
    return dict(key=e.digest(case.prompts()[1]), scores=scores)


def margin(case, record):
    """Log preference for the first mention over the second in this presentation."""
    if record["key"] != e.digest(case.prompts()[1]) or set(record["scores"]) != set(case.clocks):
        raise ValueError("score belongs to another prompt")
    totals = []
    for clock in case.clocks:
        terms = record["scores"][clock]
        if len(terms) != 4 or not all(type(x) in (float, int) and isfinite(x) and x <= 0 for x in terms):
            raise ValueError("invalid clock scores")
        totals.append(fsum(terms))
    gap = totals[0]-totals[1]
    if not isfinite(gap):
        raise ValueError("non-finite score gap")
    return gap


def paired(case, original, swapped):
    # In the second presentation the slot order is the same while values are reversed.
    return margin(case, original)/2 + margin(exchanged(case), swapped)/2


def position(gap):
    if abs(gap) < MIN_GAP:
        return None
    return 0 if gap > 0 else 1


def check_probes(pattern, records):
    """Cache model consistency by wording. These probes carry no ground-truth labels."""
    if len(records) != len(PROBES):
        raise ValueError("incomplete probe group")
    votes = []
    for spec, (before, after) in zip(PROBES, records):
        votes.append(position(paired(synthetic(pattern, *spec), before, after)))
    return tuple(votes)


def support(case, votes):
    # No probe sharing the actual pair or route may count as independent support.
    if len(votes) != len(PROBES):
        raise ValueError("wrong probe count")
    choices = [v for v, (bus, a, b) in zip(votes, PROBES)
               if bus != case.route and {a, b} != set(case.clocks)]
    return choices.count(0), choices.count(1)


@dataclass(frozen=True)
class Outcome:
    decision: e.Decision
    previous: e.Decision
    support: Tuple[int, ...] = ()
    gap: Optional[float] = None


def decide(memory, route, evidence, measure, score, probes):
    """Inference API. Callbacks are lazy; no verifier, answer key or partner is supplied."""
    case = inspect(route, evidence)
    if isinstance(case, e.Decision):
        return Outcome(case, case)
    if len(memory.lessons) < e.K or measure is None:
        cold = e.Decision("ABSTAIN", "insufficient experience" if len(memory.lessons) < e.K
                          else "no model signals", (case.line,))
        return Outcome(cold, cold)
    raw = measure(case)
    trace = e.observe(case, raw)
    previous = e.route(case, trace, memory.lessons)

    def hold(reason, counts=(), gap=None):
        return Outcome(e.Decision("ABSTAIN", reason, (case.line,)), previous, counts, gap)

    # A confirmed deferral or conflicting labels for the same structure veto recovery.
    verified = {x.slot for x in memory.lessons if x.trace.text == trace.text}
    if 2 in verified or len(verified) > 1:
        return hold("verified veto")
    if previous.time:
        if verified and case.clocks.index(previous.time) not in verified:
            return hold("verified veto")
        return Outcome(previous, previous)
    if previous.reason not in ("insufficient experience", "actions disagree"):
        return Outcome(previous, previous)
    counts = support(case, probes[form(case)])
    if max(counts) < e.SUPPORT:
        return hold("inconsistent probes", counts)
    slot = counts.index(max(counts))
    if verified and slot not in verified:
        return hold("verified veto", counts)
    gap = paired(case, local(case, raw["scores"][1]), score(exchanged(case)))
    if position(gap) != slot:
        return hold("weak or opposing comparison", counts, gap)
    return Outcome(e.Decision("TIME", "paired evidence", (case.line,), case.clocks[slot]),
                   previous, counts, gap)
