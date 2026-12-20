"""Can we leave every exclusion record blank and still compute the same outputs?"""

import json
from collections import Counter
from itertools import product

from attack import PATTERNS, rec
from circuit import (
    Engine,
    Program,
    count,
    fixture,
    lesson,
    outputs,
    record,
    require,
    simulate,
    sweep,
    word,
)


def bypass(p, banks):
    # An originally blank R routes its first arrival north to W on the next
    # tick. Replace the timed R input by that later W input; leave R idle.
    mask = sum(1 << (bank+5*i) for bank in banks for i in range(8))
    require(not any(x & mask for x in p.base), "unexpected R drive")
    require(not any(1 << w.site & mask for w in p.links), "record is a wire source")
    links = tuple(w._replace(later=w.later+1, dest=w.dest+1) if mask >> w.dest & 1 else w for w in p.links)
    return Program(p.boards, p.base, links).check(), mask


def compare(a, b, mask, totals):
    require(len(a) == len(b), "changed clock")
    written = 0
    for x, y in zip(a, b):
        require(not (written & x.active), "second hit on original R")
        written |= mask & x.active
        require(not (y.bits & mask or y.active & mask), "record used in bypass")
        require(x.active & ~mask == y.active and x.bits & ~mask == y.bits, "non-record mismatch")
        # In the original this is a local arrival; in the variant it is a
        # scheduled injection next tick. Those pending planes can differ.
        require(x.pending ^ y.pending == (x.active & mask) << 1, "wrong replacement path")
    totals["visits_removed"] += count(written)
    totals["ticks"] += len(a)


def raw():
    totals = Counter()
    for groups in product(tuple(product((0, 1), repeat=3)), repeat=4):
        p, _ = fixture.fixture(groups)
        q, mask = bypass(p, (0,))
        compare(simulate(p), simulate(q), mask, totals)
        totals["histories"] += 1
    return totals


def recovery():
    p, ss, early, final = rec.compile_recovery()
    q, mask = bypass(p, rec.BANKS)
    totals = Counter(links_changed=sum(x != y for x, y in zip(p.links, q.links)))
    old, new = Engine(p), Engine(q)
    engine, taps = rec.final_reader(p)
    observed = set()
    for codes in product(range(16), repeat=3):
        drives = rec.inputs(p, ss, codes)
        # Recheck the launch reservation with real samples inserted.
        actual = Program(q.boards, drives, q.links).check()
        a, b = old.run(inputs=drives), new.run(inputs=drives)
        compare(a, b, mask, totals)
        rec.locked(b, ss)
        require(rec.pick(a, early) == rec.pick(b, early) and rec.pick(a, final) == rec.pick(b, final),
                "vote changed")
        totals["histories"] += 1
        key = b[-1].bits >> rec.FINAL
        if key not in observed:
            require(b == simulate(actual), "scalar bypass mismatch")
            require(record(8, key, 1) == record(8, a[-1].bits >> rec.FINAL, 0), "different exclusions")
            x = simulate(engine.program, a[-1].bits)
            y = simulate(engine.program, b[-1].bits)
            require(outputs(x, taps) == outputs(y, taps) and all(i.active == j.active for i, j in zip(x, y)),
                    "changed final query")
            observed.add(key)
            totals["query_pairs"] += len(taps)//2
    require(len(observed) == 9, "new states")
    return totals


def sessions():
    totals = Counter()
    for order, r, pin, late in product((0, 1), (0, 1), range(8), (0, 1)):
        old = new = 0
        query, taps = sweep(r)
        for k, pattern in enumerate(PATTERNS):
            d = word(pattern, order)
            p = lesson(word(d, r), d >> pin & 1)
            q, mask = bypass(p, (0,))
            a, b = simulate(p, old), simulate(q, new)
            compare(a, b, mask, totals)
            old, new = a[-1].bits, b[-1].bits
            for _ in range(1 if not late else 4 if k == 3 else 0):
                a, b = simulate(query, old), simulate(query, new)
                compare(a, b, mask, totals)
                require(outputs(a, taps) == outputs(b, taps), "changed session answers")
                totals["query_pairs"] += len(taps)//2
                old, new = a[-1].bits, b[-1].bits
        totals["histories"] += 1
    return totals


if __name__ == "__main__":
    print(json.dumps({"bank": raw(), "sessions": sessions(), "recovery": recovery()}, sort_keys=True))
