"""Learn a parity from raw bits. The cells compute all candidate parities.

No hidden target enters compile_history. Only the two label strobes use y;
both occur strictly after the corresponding output. Queries have no strobes.
"""

from collections import Counter
from itertools import product

from fabric import Grid
from learn import Program, Wire, record, simulate

# In this bank every prediction depends on two of four raw input bits.
# The order is fixed and independent of the examples or target.
BANK = (9, 12, 3, 6)
QUERIES = tuple(range(16))
LEAF = (Grid(1, 3), Grid(2, 1))


def reduction(n, start, links):
    layer = [5*i+2 for i in range(n)]
    j = 5*n
    while len(layer) > 1:
        parents = []
        for left, right in zip(layer[::2], layer[1::2]):
            links.extend((Wire(start, left, start+1, j+2), Wire(start, left, start+2, j+2),
                          Wire(start, right, start+2, j+1), Wire(start, right, start+3, j+1)))
            parents.append(j+3)
            j += 4
        layer = parents
        start += 3
    return start, layer[0]


def compile_history(history, *, cut=False, bank=BANK, width=4):
    """Each history entry is (raw bit word, optional teacher bit).

    The choice to teach (including a no-op slot for a withheld label) is
    public. Inference is read-only. No parity or target lookup in this path.
    """
    n = len(bank)
    if width < 1 or n < 1 or n & (n-1) or any(not 0 <= m < 1 << width for m in bank):
        raise ValueError("invalid parity bank")
    links, events, samples, strobes = [], [], [], []
    for x, y in history:
        if not 0 <= x < 1 << width or y not in (0, 1, None, "withhold"):
            raise ValueError("bad example")
        t = len(events)
        s = t+width+1
        answer, tap = reduction(n, s+2, links)
        samples.append((answer, tap))
        # The last replay of a raw input can still reach Z one tick later.
        k = max(t+2*width+3, answer+1, s+4)
        events.extend([0]*(k-t+(12 if y is not None else 0)))
        if y is not None:
            strobes.append(k)
        for i, mask in enumerate(bank):
            r = 5*i
            w, v, g, z = r+1, r+2, r+3, r+4
            # G toggles once for each selected 1. Read twice, then repeat
            # the very same inputs to restore G. The tap Z emits h, then !h.
            for j in range(width):
                if (mask >> j) & 1 and (x >> j) & 1:
                    events[t+j] |= 1 << g
                    events[t+width+2+j] |= 1 << g
            events[s-1] |= 1 << g
            events[s] |= 1 << g
            links.extend((Wire(s, z, s+1, w), Wire(s, z, s+2, w)))
            if y is None:
                continue
            for label in (0, 1):
                u = k+6*label
                if y == label:
                    events[u] |= 1 << g
                    events[u+4] |= 1 << g
                # Both phases always run, sampling h and !h respectively.
                links.extend((Wire(s+label, z, u, w), Wire(s+label, z, u+1, w),
                              Wire(u+1, v, u+2, g), Wire(u+1, v, u+3, g)))
                if not cut:
                    # Only R receives this copy. Its first NORTH departure
                    # is the only way to permanently change W.
                    links.append(Wire(u+3, z, u+4, r))
    if strobes and strobes[-1]+12 == len(events):
        # If teaching ends the stream, explicitly drain a possible V arrival.
        # Otherwise the next probe already consumes it at its first tick.
        events.append(0)
    program = Program(LEAF*n+(Grid(2, 2),)*(n-1), tuple(events), tuple(links)).check()
    return program, samples, strobes


def ones(x):
    return bin(x).count("1")  # noqa: FURB161 - Python 3.9


def parity(mask, x):
    """Scoring only."""
    return ones(mask & x) % 2


def trials():
    """All ordered training pairs, including every repeat. Query order fixed."""
    for cut in (False, True):
        for target, a, b in product(BANK, QUERIES, QUERIES):
            examples = ((a, parity(target, a)), (b, parity(target, b)))
            history = (*examples, *((x, None) for x in QUERIES))
            yield cut, target, history, compile_history(history, cut=cut)


def score(cut, target, history, compiled, trace, stats):
    program, samples, strobes = compiled
    if len(trace) != len(program.base):
        raise ValueError("incorrect trace length")
    old = 0
    for t, step in enumerate(trace):
        new = record(4, step.bits, 0)
        if old & ~new or record(4, step.active, 0) != (old ^ new):
            raise ValueError("reactivated record")
        stats["frozen_bit_ticks"] += ones(old)
        stats["writes"] += ones(old ^ new)
        if new != old and t not in {k+i for k in strobes for i in (4, 10)}:
            raise ValueError("unauthorized write")
        old = new
    stats["histories"] += 1
    live = set(BANK)
    seen = set()
    for i, ((x, y), (when, site)) in enumerate(zip(history, samples)):
        actual = (trace[when].active >> site) & 1
        # Separate version-space computation uses only labels received so far.
        possibilities = {parity(h, x) for h in live}
        expected = any(parity(h, x) for h in (BANK if cut else live))
        if actual != expected or target not in live:
            raise ValueError("wrong pre-label answer")
        start = 26*i if i < 2 else 52+14*(i-2)
        for j, h in enumerate(BANK):
            bit = parity(h, x)
            if tuple((trace[start+t].active >> (5*j+4)) & 1 for t in (5, 6)) != (bit, 1-bit):
                raise ValueError("bad physical parity rails")
        stats["candidate_pairs"] += 4
        truth = parity(target, x)
        if y is not None:
            if y != truth or when >= strobes[i]:
                raise ValueError("label precedes prediction or inconsistent task")
            stats["training_errors"] += actual != y
            seen.add(x)
            live = {h for h in live if parity(h, x) == y}
            if i == 1:
                stats["identifying_prefixes"] += len(live) == 1
            continue
        stats["queries"] += 1
        stats["errors"] += actual != truth
        if x in seen:
            continue
        stats["unseen"] += 1
        stats["unseen_errors"] += actual != truth
        kind = "ambiguous" if len(possibilities) > 1 else "forced"
        stats[kind] += 1
        stats[kind+"_errors"] += actual != truth
        if len(live) == 1:
            stats["unique_unseen"] += 1
            stats["unique_errors"] += actual != truth
        # Lookup sees no exact match here. Compare both constant defaults.
        stats["lookup_zero_errors"] += truth
        stats["lookup_one_errors"] += 1-truth
    mask = 0 if cut else sum(1 << j for j, h in enumerate(BANK) if h not in live)
    if (old, record(4, trace[-1].bits, 1)) != (mask, mask):
        raise ValueError("bad frozen or working record")


def survey():
    stats = [Counter(), Counter()]
    for cut, target, history, compiled in trials():
        score(cut, target, history, compiled, simulate(compiled[0]), stats[cut])
    return stats


if __name__ == "__main__":
    for name, result in zip(("intact", "cut"), survey()):
        print(name, dict(result))
