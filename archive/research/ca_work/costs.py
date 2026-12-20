"""Per-question law and matched experiments. All observations are from ticks."""

import json
from collections import Counter
from functools import lru_cache
from itertools import permutations, product

from circuit import (
    Engine,
    Program,
    activity,
    audit,
    count,
    fixture,
    launch,
    lesson,
    oracle,
    outputs,
    reader,
    record,
    require,
    simulate,
    sweep,
    word,
)


def law(n, live, x):
    """Count distinct (block, answer) pairs at each scale, independent of timing."""
    leaves = [i for i in range(n) if live >> i & 1]
    levels = [len({(i >> k, x >> i & 1) for i in leaves}) for k in range(n.bit_length())]
    copies = 2*sum(levels[:-1])
    return 3*n+copies+sum(levels[1:]), copies


def synthetic(n, live):
    return sum(3 << (5*j) for j in range(n) if not live >> j & 1)


def subsets():
    p, taps = sweep(False)
    slot, _ = reader(8)
    width = len(slot.base)
    expected = Engine(p)
    pairs, singles = [], []
    for live in range(256):
        state = synthetic(8, live)
        trace = simulate(p, state)
        require(trace == expected.run(state), "different switch traces")
        require(outputs(trace, taps) == bytes(oracle(live, x) for x in range(256)), "wrong rails")
        a, b = [], []
        for x in range(256):
            start = x*width*2
            block = trace[start:start+2*width]
            visits = sum(count(t.active) for t in block)
            fired = sum(block[w.tick+offset].active >> w.site & 1 for w in slot.links for offset in (0, width))
            require((visits, fired) == law(8, live, x), "block count mismatch")
            a.append(visits)
            b.append(sum(count(t.active) for t in block[:width]))
        pairs.append(a)
        singles.append(b)
    result = {}
    for name, table in (("pair", pairs), ("single", singles)):
        differences = Counter()
        for live in range(256):
            for pin in fixture.PINS:
                if live & pin:
                    differences.update(a-b for a, b in zip(table[live], table[live ^ pin]))
        require(min(differences) == (2 if name == "pair" else 0) and max(differences) == 9,
                "unexpected removal bound")
        result[name] = dict(sorted(differences.items()))
    return result


def scaling():
    results = {}
    for d in range(1, 11):
        n = 1 << d
        slot, tap = reader(n)
        full = (1 << n)-1
        even = full//3
        inputs = (0, full, 1, full ^ 1, even, full ^ even)
        states = (full, even, (1 << (n//2))-1, 1, 0)
        engine = Engine(slot)
        rows = []
        for live in states:
            start = synthetic(n, live)
            measured = []
            for x in inputs:
                bits = start
                hits, copies, value = 0, 0, 0
                for raw in (x, full ^ x):
                    pulse = launch(raw, n)
                    drives = (pulse, pulse, *slot.base[2:])
                    trace = engine.run(bits, drives)
                    if n <= 128:
                        require(trace == simulate(Program(slot.boards, drives, slot.links), bits), "scale trace")
                    hits += sum(count(t.active) for t in trace)
                    copies += sum(trace[w.tick].active >> w.site & 1 for w in slot.links)
                    value = 2*value+(trace[-1].active >> tap & 1)
                    bits = trace[-1].bits
                require(value == oracle(live, x) and (hits, copies) == law(n, live, x), "scale mismatch")
                require(all(record(n, bits, i) == full ^ live for i in (0, 1)), "record change")
                measured.append(hits)
            rows.append(measured)
        require(set(rows[-2]) == {3*n+3*d} and set(rows[-1]) == {3*n}, "floor mismatch")
        results[n] = rows
    return results


@lru_cache(maxsize=16)
def lesson_engine(drive, bit):
    return Engine(lesson(drive, bit))


@lru_cache(maxsize=2)
def query_engine(reverse):
    return Engine(sweep(reverse)[0])


def episode(pin, reverse, late, *, scalar=False, observe=None, drives=fixture.DRIVES):
    """Teacher supplies triplets only. No live set, source ID or decision enters execution."""
    state, live = 0, 255
    responses = bytearray()
    totals = Counter()
    footprints = 0
    detail = []

    def run(engine, phase):
        nonlocal state, footprints
        program = engine.program
        trace = engine.run(state)
        if scalar:
            require(trace == simulate(program, state), "scalar mismatch")
        hits, frozen, touched = audit(trace, state)
        fired = sum(trace[w.tick].active >> w.site & 1 for w in program.links)
        if observe is not None:
            observe(trace)
        state = trace[-1].bits
        footprints |= touched
        totals["ticks"] += len(trace)
        totals["scheduled"] += len(program.links)
        totals["launches"] += sum(count(v) for v in program.base)
        totals["frozen"] += frozen
        totals[phase+"_visits"] += hits
        totals[phase+"_copies"] += fired
        return trace, hits

    for i, drive in enumerate(drives):
        bit = int(bool(pin & drive))
        trace, _ = run(lesson_engine(word(drive, reverse), bit), "teach")
        fixture.check_records(trace, (21,), trace[0].bits ^ trace[0].active)
        live &= drive if bit else 255 ^ drive
        require(record(8, state, 0) == word(live ^ 255, reverse), "wrong lesson")
        for _ in range((4 if i == 3 else 0) if late else 1):
            trace, hits = run(query_engine(reverse), "ask")
            records = sum(1 << (5*j) for j in range(8))
            require(not any(t.active & records for t in trace), "record touched on query")
            out = outputs(trace, sweep(reverse)[1])
            require(out == bytes(oracle(live, x) for x in range(256)), "query status")
            require(all(v in (3, 1+bool(pin & x)) for x, v in enumerate(out)), "wrong definite answer")
            totals["defer"] += out.count(3)
            totals["decide"] += len(out)-out.count(3)
            responses.extend(out)
            detail.append(hits)
    totals["footprint"] = count(footprints)
    return bytes(responses), totals, detail


def sessions(backward=False):
    rows = []
    differences = [Counter() for _ in range(4)]
    drives = tuple(word(v, backward) for v in fixture.DRIVES)
    for late, j in product((False, True), range(8)):
        pairs = []

        def collect(trace, pairs=pairs):
            if len(trace) == 5632:
                pairs.append([sum(count(t.active) for t in trace[k:k+22]) for k in range(0, 5632, 22)])

        a_run, b_run = (episode(1 << j, rev, late, scalar=True, observe=collect, drives=drives)
                        for rev in (False, True))
        require(a_run[0] == b_run[0], "layout changed answers")
        for i, (a, b) in enumerate(zip(pairs[:4], pairs[4:])):
            savings = [y-x if backward else x-y for x, y in zip(a, b)]
            require(min(savings) >= 0 and (not late or not max(savings)), "matched layout reversal")
            if not late:
                differences[i].update(savings)
        for field in ("ticks", "scheduled", "launches", "decide", "defer", "frozen"):
            require(a_run[1][field] == b_run[1][field], "unmatched "+field)
        for rev, (_, totals, detail) in enumerate((a_run, b_run)):
            rows.append({"policy": "late" if late else "between", "pin": j, "reversed": rev,
                         "sweeps": detail, **totals})
    return {"runs": rows, "per_question": differences}


def placements():
    """Every assignment of eight named pins to the same balanced tree.

    Score the first two sweeps across all hidden pins. After the third
    observation every layout is a singleton and has identical query cost.
    """
    costs = [activity.cost(live) for live in range(256)]
    for m in (2, 4):
        for live in range(256):
            if count(live) == m:
                require(costs[live] == sum(law(8, live, x)[0]-24 for x in range(256)), "placement law")
    scores = Counter()
    for positions in permutations(range(8)):
        total = 0
        for classes in (2, 4):
            for y in range(classes):
                physical = sum(1 << positions[j] for j in range(y, 8, classes))
                total += (8//classes)*costs[physical]
        scores[total] += 1
    # Same logical question x=5, after the first low-bit response is zero.
    # Both layouts group even pins together. One also groups 0 and 2.
    p, _ = reader(8)
    hits = []
    for positions in ((0, 4, 2, 6, 1, 5, 3, 7), (0, 4, 1, 5, 2, 6, 3, 7)):
        state = synthetic(8, 15)
        result = visits = 0
        for x in (5, 250):
            u = launch(sum(1 << positions[j] for j in range(8) if x >> j & 1))
            trace = simulate(Program(p.boards, (u, u, *p.base[2:]), p.links), state)
            result = 2*result+(trace[-1].active >> 67 & 1)
            visits += sum(count(t.active) for t in trace)
            state = trace[-1].bits
        require(result == 3, "changed status on skewed input")
        hits.append(visits)
    require(hits[0] > hits[1], "missing skewed workload counterexample")
    return {"tree_totals": scores, "single_question": hits}


if __name__ == "__main__":
    print(json.dumps({"removals": subsets(), "scale": scaling(), "sessions": sessions(),
                      "crossover": sessions(True), "placements": placements()}, sort_keys=True))
