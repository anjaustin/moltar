"""Use an exact, independently verified role before asking the model to infer it."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import withdrawal
from withdrawal import e, r


def direct(memory, route, evidence):
    result = withdrawal.direct(memory, route, evidence)
    if result is not None:
        return result
    case = r.inspect(route, evidence)
    # The closed grammar fixes a role across changes of bus and clock values.
    # The 24 permitted forms have distinct signatures (checked in the manifest).
    signature = e.structure(case)
    matches = [item for item in memory.lessons if item.trace.text == signature]
    labels = {item.slot for item in matches}
    if 2 in labels or len(labels) > 1:
        return e.Decision("ABSTAIN", "verified veto", (case.line,))
    current = e.digest(sorted(case.clocks))
    groups = {item.trace.group for item in matches if item.trace.group != current}
    if len(groups) < e.SUPPORT:
        return None
    slot, = labels
    return e.Decision("TIME", "verified role", (case.line,), case.clocks[slot])


def decide(memory, route, evidence, measure, score, probes):
    answer = direct(memory, route, evidence)
    if answer is not None:
        return r.Outcome(answer, answer)
    return r.decide(memory, route, evidence, measure, score, probes)
