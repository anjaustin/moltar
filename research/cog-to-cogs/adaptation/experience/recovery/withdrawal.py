"""Post-experiment safeguard. Keep explicit withdrawals outside model voting."""
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recover as r
from recover import e


def direct(memory, route, evidence):
    """Return a structural decision, or None to consult the frozen policy."""
    case = r.inspect(route, evidence)
    if isinstance(case, e.Decision):
        return case
    pattern = r.form(case)
    if "no longer" not in pattern:
        return None
    # Only inside the admitted, unconditional two-clock grammar. Require two
    # single-clock clauses and exactly one negated predicate before its clock.
    clauses = re.split(" (?:and|but) ", pattern)
    negative = [i for i,c in enumerate(clauses) if "no longer" in c.partition("#")[0]]
    if (len(clauses) != 2 or any(c.count("#") != 1 for c in clauses)
            or len(negative) != 1 or pattern.count("no longer") != 1):
        return e.Decision("ABSTAIN", "unclear withdrawal", (case.line,))
    active = 1-negative[0]
    signature = e.structure(case)
    if any(t.trace.text == signature and t.slot != active for t in memory.lessons):
        return e.Decision("ABSTAIN", "verified veto", (case.line,))
    return e.Decision("TIME", "explicit withdrawal", (case.line,), case.clocks[active])


def decide(memory, route, evidence, measure, score, probes):
    answer = direct(memory, route, evidence)
    if answer is not None:
        return r.Outcome(answer, answer)
    return r.decide(memory, route, evidence, measure, score, probes)
