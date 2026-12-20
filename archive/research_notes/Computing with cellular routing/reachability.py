"""Exact 3x3 identification experiment. Run with -B -S; --scalar-only needs no checkout."""

import argparse
from collections import Counter, namedtuple
from functools import lru_cache, reduce
from itertools import combinations
from operator import or_
from pathlib import Path
import sys

S = tuple(range(512))
XY = tuple((i % 3, i // 3) for i in range(9))
# In order 00,10,01,11. Same letter means identical (successor, answer) columns.
SLOTS = {5: "0123", 4: "E123", 6: "DF23"}
Step = namedtuple("Step", "to bit")


def scalar(s, ticks):
    """Coordinates only during a tick. Each occupied cell departs once, even after OR."""
    b = {p: (s >> i) & 1 for i, p in enumerate(XY)}
    active, bit = set(), None
    for t, incoming in enumerate(ticks):
        assert active.isdisjoint(incoming) and len(set(incoming)) == len(incoming)
        active.update(incoming)
        if t == 6:
            bit = int((2, 2) in active)
        arriving = set()
        for x, y in active:
            dest = (x + 1, y) if b[x, y] else (x, y + 1)
            if dest in b:
                arriving.add(dest)
            b[x, y] ^= 1
        active = arriving
    assert not active
    return sum(b[p] << i for i, p in enumerate(XY)), bit


def measure(engine):
    steps, schedules = {}, set()
    for slot, keys in SLOTS.items():
        for i, key in enumerate(keys):
            a, b = i % 2, i // 2
            ticks = [[] for _ in range(12)]
            ticks[0 if a else 4].append((1, 0))
            ticks[1 if b else slot].append((0, 1))
            ticks[2].append((0, 0))
            ticks[6].append((0, 0))
            ticks[7].append((2, 0))
            ticks[9].append((0, 2))
            schedule = tuple(sum(1 << (x + 3*y) for x, y in row) for row in ticks)
            schedules.add(schedule)
            rows = [scalar(s, ticks) for s in S]
            if engine:
                frame = engine.gate(a, b, late_b=slot)
                assert (frame.inputs, frame.probes) == (schedule, ((6, 8),))
                for s, row in enumerate(rows):
                    r = frame.run(s)
                    assert row == (r.state, r.answer), (s, slot, a, b)
            step = Step(*zip(*rows))
            if key in steps:
                assert steps[key] == step
            steps[key] = step
            assert step.bit == steps[str(i)].bit  # always the pre-frame table
    assert len(schedules) == 8 and len(set(steps.values())) == 7
    assert all(steps[k].to == S for k in "0123") and steps["D"].to == steps["F"].to
    for k, (to, bit) in steps.items():
        assert sorted(to) == list(S)
        assert all(bit[s] == bit[s ^ 256] and to[s] ^ 256 == to[s ^ 256] for s in S)
        if k in "ED":
            assert all(to[to[to[to[s]]]] == s for s in S)
            print(k, "states by period:", dict(sorted(Counter(
                1 if to[s] == s else 2 if to[to[s]] == s else 4 for s in S).items())))
    changed = {i for to, _ in steps.values() for s in S for i in range(9) if (to[s] ^ s) >> i & 1}
    assert changed == {4, 5, 7, 8}
    print("6144 frame cases:", "scalar + fabric" if engine else "scalar only",
          "| sites ever changed:", sorted(changed))
    return steps


def bfs(start, successors):
    distance, queue = {start: 0}, [start]
    for s in queue:
        for z in successors(s):
            if z not in distance:
                distance[z] = distance[s] + 1
                queue.append(z)
    return distance


def preload(engine):
    ports = {}
    for i in (0, 1, 2, 3, 6):
        ticks = ((XY[i],),) + ((),)*4
        ports[i] = tuple(scalar(s, ticks)[0] for s in S)
        if engine:
            grid = engine.Grid(3, 3)
            assert all(grid.walk(s, i)[0] == ports[i][s] for s in S)
    d = bfs(0, lambda s: (p[s] for p in ports.values()))
    assert (len(d), max(d.values())) == (512, 12)
    for seq, target in [((6,), 64), ((0, 0, 0, 3), 43), ((0, 0, 0, 2, 3), 15)]:
        s = 0
        for i in seq:
            s = ports[i][s]
        assert s == target
    return d


def refine(steps):
    labels, counts = (0,)*512, []
    while True:
        ids = {}
        new = []
        for s in S:
            key = tuple((b[s], labels[t[s]]) for t, b in steps.values())
            new.append(ids.setdefault(key, len(ids)))
        new = tuple(new)
        if new == labels:
            return labels, counts
        labels = new
        counts.append(len(ids))


def trace(steps, s, word):
    bits = ""
    for k in word:
        to, bit = steps[k]
        bits += str(bit[s])
        s = to[s]
    return bits, s


def adaptive(steps, label, reps, upper):
    """Exact worst-case identification depth. A non-splitting move can still help."""
    @lru_cache(None)
    def possible(belief, depth):
        if len(belief) <= 1:
            return True
        if len(belief) > 2**depth:
            return False
        for to, bit in steps.values():
            branches = ([], [])
            for s in belief:
                branches[bit[s]].append(reps[label[to[s]]])
            if all(possible(tuple(sorted(b)), depth-1) for b in branches):
                return True
        return False

    return next(d for d in range(upper+1) if possible(reps, d))


def certify(steps, label, reps, word, restore):
    """Check the witness and exclude every shorter word (including interleaved reads)."""
    runs = [trace(steps, s, word) for s in S]
    assert len({bits for bits, _ in runs}) == len(reps)
    assert all(bits == runs[reps[label[s]]][0] for s, (bits, _) in enumerate(runs))
    assert not restore or all(end == s for s, (_, end) in enumerate(runs))
    moves = {k: a for k, a in steps.items() if a.to != S}
    reads = steps.keys() - moves.keys()
    # A block indistinguishable under moves alone needs ceil(log2(size)) reads.
    blind, _ = refine(moves)
    size = max(Counter(blind[s] for s in reps).values())
    min_reads = (size-1).bit_length()
    pairs = list(combinations(range(len(reps)), 2))
    all_pairs = (1 << len(pairs)) - 1

    @lru_cache(None)
    def split(column):
        return sum(1 << i for i, (u, v) in enumerate(pairs) if column[u] != column[v])

    def check(at, left, known, options):
        def test(k):
            bit = steps[k].bit
            return split(tuple(bit[at[s]] for s in reps))

        if restore:
            # Relaxation: grant every move's answer free at every prefix. Then
            # D and F are interchangeable, and failure still proves impossibility.
            for k in moves:
                known |= test(k)
        options = options | {test(k) for k in reads}
        if not restore or at == S:
            missing = all_pairs ^ known
            useful = {v & missing for v in options} - {0}
            if reduce(or_, useful, 0) == missing:
                # Read-only frames commute at each prefix. Extra tests cannot hurt.
                for chosen in combinations(useful, min(left, len(useful))):
                    assert reduce(or_, chosen, 0) != missing, ("shorter candidate", word)
        if left > min_reads:
            for k in generators:
                to = steps[k].to
                check(tuple(to[s] for s in at), left-1, known | test(k), options)

    generators = {a.to: k for k, a in moves.items()}.values() if restore else moves
    if len(word)-1 >= min_reads:
        check(S, len(word)-1, 0, set())
    print("  shortest", "restoring" if restore else "preset", len(word), word,
          "| tied under moves alone:", size, "| required reads >=", min_reads)


def analyze(steps, table, boot, preset, restoring):
    label, counts = refine(steps)
    reps = tuple(label.index(i) for i in range(len(set(label))))
    moves = {a.to for a in steps.values()} - {S}
    quotient = {tuple(label[t[s]] for s in reps) for t in moves}
    assert all(len(set(t)) == len(reps) for t in quotient)
    print("".join(steps), "refinement", counts, "largest class", max(Counter(label).values()))
    print("  word permutations (physical, quotient):", *(
        len(bfs(identity, lambda p: (tuple(t[s] for s in p) for t in maps)))
        for identity, maps in [(S, moves), (tuple(range(len(reps))), quotient)]))
    hist, orbits, remaining = Counter(), set(), set(S)
    while remaining:
        c = bfs(min(remaining), lambda s: (t[s] for t in moves))
        assert remaining.issuperset(c)
        remaining.difference_update(c)
        ops = sorted({table[s] for s in c})
        classes = frozenset(label[s] for s in c)
        hist[len(c), len(ops), len(classes)] += 1
        orbits.add(classes)
        if len(c) == 16 or set(c) & {0, 43, 64}:
            print("  component", min(c), "fields", len(c), "tables", ops, "classes", len(classes))
    print("  (fields, tables, classes): multiplicity", dict(sorted(hist.items())))
    print("  components (physical, quotient):", sum(hist.values()), len(orbits),
          "| quotient by size", dict(sorted(Counter(map(len, orbits)).items())))
    print("  worst shortest preload (class, component):",
          max(min(boot[s] for s in S if label[s] == i) for i in range(len(reps))),
          max(min(boot[s] for s in S if label[s] in o) for o in orbits))
    print("  shortest worst-case adaptive", adaptive(steps, label, reps, len(preset)))
    certify(steps, label, reps, preset, False)
    certify(steps, label, reps, restoring, True)
    assert label[2] == label[5] == label[7] and label[0] == label[256]
    assert all((to[s], bit[s]) == (s, 0) for to, bit in steps.values() for s in (2, 5))
    if "E" in steps:
        witness = [trace(steps, s, "EE2") for s in (0, 15)]
        assert witness == [("001", 416), ("000", 431)]
        assert all(trace(steps, 0, a+b)[0] == trace(steps, 15, a+b)[0]
                   for a in steps for b in steps)
        print("  EE2 from 0, 15 (bits, field):", witness)
    if "D" in steps:
        assert trace(steps, 0, "D") == ("0", 32)
        assert trace(steps, 0, "DD") == ("00", 256)
        for start, probe in [(0, "23D3DDD"), (15, "3F3FFF")]:
            c = bfs(start, lambda s: (t[s] for t in moves))
            assert all(trace(steps, s, probe)[1] == s for s in S)
            codes = {s: trace(steps, s, probe)[0][:-3] for s in sorted(c) if s < 256}
            assert len(set(codes.values())) == len({label[s] for s in c}) == 8
            print("  boot", start, probe, "before final three moves:", codes)


def main():
    if not __debug__:
        raise SystemExit("Assertions required; remove -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scalar-only", action="store_true")
    engine = None
    if not parser.parse_args().scalar_only:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ca_routing"))
        import fabric as engine
    steps = measure(engine)
    table = tuple(sum(steps[k].bit[s] << i for i, k in enumerate("0123")) for s in S)
    boot = preload(engine)
    print("Isolated preloads:", len(boot), "states, max distance", max(boot.values()))
    for keys, preset, restoring in [
        ("0123", "0123", "0123"),
        ("E123", "123E123E1", "123E1E3E2E"),
        ("0123EDF", "23EEF23E2F3", "23E2F23FEF3FEFFEFF"),
    ]:
        analyze({k: steps[k] for k in keys}, table, boot, preset, restoring)


if __name__ == "__main__":
    main()
