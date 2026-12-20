"""CPU audit of the feedback experiments. Run with python3 -B -I -S."""

import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

if not __debug__:
    raise SystemExit("Assertions required; remove -O/-OO.")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ca_routing"))
from fabric import Grid, gate

B, WORDS = (0, 1), tuple(range(512))
GRID, BOOT, S = Grid(3, 3), (0, 0, 0, 3, 6, 6), (171, 267)
PAIRS = tuple(product(B, repeat=2))


def read(s, a, b):
    return gate(a, b).query(s)


def independent(s, a, b, late):
    """Sweep sites in topological order; sets merge simultaneous arrivals."""
    visits = [{2, 6}, {0 if a else 4}, {7}, {1 if b else late},
              set(), set(), {9}, set(), set()]
    for i, times in enumerate(visits):
        for t in sorted(times):
            assert t < 12
            if (s >> i) & 1:
                if i % 3 < 2:
                    visits[i+1].add(t+1)
            elif i < 6:
                visits[i+3].add(t+1)
            s ^= 1 << i
    return s, int(6 in visits[8])


def reach(start, maps):
    seen, queue = {start}, [start]
    for s in queue:
        for m in maps:
            if m[s] not in seen:
                seen.add(m[s])
                queue.append(m[s])
    return seen


def census():
    ports = [tuple(GRID.walk(s, i)[0] for s in WORDS) for i in set(GRID.ports)]
    assert reach(0, ports) == set(WORDS) and GRID.load(0, BOOT) == S[0]
    rows = [tuple(read(s, a, b) for b, a in PAIRS) for s in WORDS]
    maps, schedules = {}, set()
    for a, b, late in product(B, B, (4, 5, 6)):
        f = gate(a, b, late_b=late)
        schedules.add(f.inputs)
        assert f.probes == ((6, 8),) and len(f.inputs) == 12
        assert sum(bin(mask).count("1") for mask in f.inputs) == 6
        results = [f.run(s) for s in WORDS]
        for s, r in enumerate(results):
            assert (r.state, r.answer) == independent(s, a, b, late)
            assert r.answer == rows[s][a+2*b]
        maps[a, b, late] = tuple(r.state for r in results)
    E, D = maps[0, 0, 4], maps[0, 0, 6]
    assert len(schedules) == 8 and Counter(maps.values()) == {WORDS: 9, E: 1, D: 2}
    assert maps[1, 0, 6] == D and all(set(m) == set(WORDS) for m in (E, D))
    code = [sum(x << i for i, x in enumerate(row)) for row in rows]
    needed = (10, 9, 5, 6)
    cycles = set()
    for start in WORDS:
        orbit = reach(start, maps.values())
        by_code = {code[s]: s for s in orbit}
        if set(needed) <= by_code.keys():
            c = tuple(by_code[k] for k in needed)
            assert len(orbit) == 4 and tuple(E[s] for s in c) == c[1:] + c[:1]
            assert all(D[s] == s for s in c)
            cycles.add(c)
    assert sorted(cycles) == [(171, 411, 267, 315), (235, 475, 331, 379),
                              (427, 155, 11, 59), (491, 219, 75, 123)]
    print("512 boots; 6144 frame checks; cycles in table order", needed, sorted(cycles))
    return cycles, rows


def write(s, slots, discard=False):
    for a, late in slots:
        end = gate(a, 0, late_b=late).run(s).state
        if not discard:
            s = end
    return s


def slots(p, y):
    return [(p, 5-y)]*2 + [(1-p, 4+y)]*2


def lessons(h, k, u, v):
    return ((u, h), (1-u, h), (v, k), (1-v, k))


def register(case):
    q, log = 0, []
    for a, target in lessons(*case):
        p = a ^ q
        y = a ^ target
        q = a ^ y
        log.append((p, q))
    return log


def trial(case, arm="live", tape=()):
    s, q, log = GRID.load(0, BOOT), 0, []
    block = []
    for i, (a, target) in enumerate(lessons(*case)):
        actual = read(s, a, 0)
        assert actual == a ^ q
        p = tape[i-2] if 0 <= i-2 < len(tape) else actual
        p = {"p0": 0, "cold": a}.get(arm, p)
        y = 0 if arm == "y0" else a ^ target ^ (arm == "swap")
        if arm == "open":
            frames = [(a, 5-y)]*2 + [(0, 5)]*2
            q ^= (1-a) & y
        else:
            frames = slots(p, y)
            if arm != "frozen":
                q ^= p ^ y  # independent prediction of the whole endpoint
        s = write(s, frames, discard=arm == "frozen")
        assert s == S[q]
        log.append((actual, s))
        block.extend(frames)
        if i % 2:
            inputs, times = zip(*block)
            assert (inputs.count(0), times.count(4)) == ((6, 2) if arm == "open" else (4, 4))
            block.clear()
    return log


def one_bit():
    for q, a, b, y in product(B, repeat=4):
        p = read(S[q], a, b)
        end = write(S[q], slots(p, y))
        assert end == S[a ^ y] == write(end, slots(read(end, a, b), y))
    live = {case: trial(case) for case in product(B, repeat=4)}
    donors = {"same": (0, 0), "cross": (1, 0), "other_k": (0, 1),
              "both": (1, 1), "first_only": (1, 0)}
    zero, half, all_bad = [0]*4, [0, 8]*2, [8]*4
    expected = dict(live=zero, register=zero, same=zero, frozen=half, reset=half,
                    p0=half, y0=[4]*4, cold=half, swap=all_bad, cross=all_bad,
                    transplant=all_bad, open=[0, 0, 8, 8], other_k=all_bad,
                    both=zero, first_only=zero)
    print("Final errors: 00 01 10 11 (8 each), total /32")
    for arm in expected:
        errors = [0]*4
        for case, ref in live.items():
            h, k, u, v = case
            if arm == "register":
                reg = register(case)
                assert [(p, S[q]) for p, q in reg] == ref
                answers = [a ^ reg[-1][1] for a in B]
            else:
                tape = ()
                if arm in donors:
                    dh, dk = donors[arm]
                    tape = [p for p, _ in live[h ^ dh, k ^ dk, u, v][2:]]
                    assert tape == [v ^ h ^ dh, (1-v) ^ k ^ dk]
                    if arm == "first_only":
                        tape = tape[:1]
                log = trial(case, arm, tape)
                if arm in ("same", "live"):
                    assert log == ref
                if arm in ("cross", "first_only"):
                    assert log[2][1] == S[1-k] and log[3][0] != ref[3][0]
                if arm == "open":
                    assert log[1][1] == S[h]
                s = log[-1][1]
                if arm == "reset":
                    s = S[0]
                if arm == "transplant":
                    s = live[h, 1-k, u, v][-1][1]
                answers = [read(s, a, 1) for a in B]
            loss = [answer ^ a ^ k for a, answer in enumerate(answers)]
            assert loss[0] == loss[1]
            errors[2*h+k] += sum(loss)
        assert errors == expected[arm], (arm, errors)
        print(f"{arm:12}", *errors, sum(errors))


def update(s, a, b, y, mode="extra"):
    p = read(s, a, b)
    if mode == "original":
        return write(s, slots(p, y))
    r = read(s, a, 1-b)
    if mode == "copy":
        r = p
    if mode == "invert":
        r ^= 1
    t = b ^ r
    d = p ^ t
    return write(s, [(t, 5-y), (1-t, 4+y)] + [(1-d, 4)]*3)


def contexts(cycles, rows):
    counts = {mode: [0]*4 for mode in ("original", "copy", "invert", "extra")}
    for c in cycles:
        required = defaultdict(list)
        for i, a, b, y in product(range(4), B, B, B):
            s = c[i]
            j, other = a+2*b, a+2*(1-b)
            want = list(rows[s])
            want[j], want[j ^ 1] = y, 1-y
            # Every word restricts to one of these four rotations, all realizable.
            delta, = (k for k in range(4) if rows[c[(i+k) % 4]] == tuple(want))
            required[a, b, rows[s][j], y].append(delta)
            for mode, totals in counts.items():
                end = update(s, a, b, y, mode)
                wrong = [x ^ z for x, z in zip(rows[end], want)]
                errors = (any(wrong), wrong[j], wrong[j ^ 1], wrong[other]+wrong[other ^ 1])
                for n, e in enumerate(errors):
                    totals[n] += e
                if mode == "extra":
                    assert end == c[(i+delta) % 4] == update(end, a, b, y)
        assert len(required) == 16
        for (_, _, p, y), shifts in required.items():
            assert sorted(shifts) == ([0, 0] if p == y else [1, 3])
    assert counts == dict(original=[64, 0, 0, 128], copy=[32, 32, 32, 64],
                          invert=[64, 64, 64, 128], extra=[0]*4)
    print("Per cycle: 8 agreements (0,0), 8 conflicts (1,3); best one-answer 24/32")
    print("Errors: assignment /128, seen /128, opposite a /128, retained rows /256")
    for mode, loss in counts.items():
        print(f"{mode:12}", *loss)

    # Same a in both contexts so swapping labels crosses only the context.
    errors, probes = Counter(), Counter()
    for c in cycles:
        for s, a, first, teacher in product(c, B, B, PAIRS):
            for b in (first, 1-first):
                s = update(s, a, b, a ^ teacher[b])
            held = [read(s, 1-a, b) for b in B]
            for target in PAIRS:
                loss = sum(held[b] ^ (1-a) ^ target[b] for b in B)
                assert loss == sum(x ^ y for x, y in zip(teacher, target))
                for arm, keep in (("matched", teacher == target),
                                  ("swapped", teacher == target[::-1]), ("all", True)):
                    if keep:
                        errors[arm] += loss
                        probes[arm] += len(held)
    assert errors == dict(matched=0, swapped=256, all=1024)
    assert probes == dict(matched=512, swapped=512, all=2048)
    print("Two examples:", *(f"{k} {errors[k]}/{probes[k]}" for k in probes))


if __name__ == "__main__":
    cycles, rows = census()
    one_bit()
    contexts(cycles, rows)
