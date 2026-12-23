"""Run with python3 -IBS /path/to/check.py from Moltar's root. Reads sources only."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
import sys

if not __debug__:
    sys.exit("requires assertions")
src = Path("archive/research/ca_routing").resolve()
for f, h in (("fabric.py", "de005562fbe6e40272aa65bd3d46c7e06673c3faeb31cc5bbfecdc898d116887"),
             ("learn.py", "b9b422c3e7db37986e451dd72556a337371e6594790cee2cb24bcf747375122d")):
    assert sha256((src/f).read_bytes()).hexdigest() == h
sys.path.insert(0, str(src))
from fabric import Grid, gate
from learn import Program, Wire, simulate

G = Grid(3, 3)
PORTS = sorted(set(G.ports))
Q = [gate(x % 2, x // 2) for x in range(4)]
RULE = [sum(q.query(s) << x for x, q in enumerate(Q)) for s in range(512)]
MOVE = {p: [G.walk(s, p)[0] for s in range(512)] for p in PORTS}
assert all(sorted(m) == list(range(512)) for m in MOVE.values())


def coverage(ports):
    """Each mistake advances a binary counter. Route by the first zero before increment."""
    cycle = [MOVE[ports[(i & -i).bit_length()-1]] for i in range(1, (1 << (len(ports)-1))+1)]
    seen, total = set(), 0
    for start in range(512):
        if start in seen:
            continue
        s, rules, count = start, set(), 0
        while s not in seen:
            seen.add(s)
            count += 1
            for move in cycle:
                rules.add(RULE[s])
                s = move[s]
        assert s == start
        total += count * len(rules)
    return total


def search():
    for depth in range(5):
        scores = {p: coverage(p) for p in product(PORTS, repeat=depth+1)}
        best = max(scores, key=scores.get)
        print("depth, assignments, best, first best, perfect:", depth, len(scores),
              scores[best], best, sum(v == 8192 for v in scores.values()))
    # Even arbitrary adaptive routing among two fixed ports stays in a component.
    for pair in combinations(PORTS, 2):
        seen = set()
        for start in range(512):
            if start in seen:
                continue
            component = [start]
            seen.add(start)
            for s in component:
                for p in pair:
                    t = MOVE[p][s]
                    if t not in seen:
                        component.append(t)
                        seen.add(t)
            assert len({RULE[i] for i in component}) < 16


def frame(x, y):
    """First complete wiring from the search. No state-dependent choice of drive or wire."""
    boards = (G, Grid(2, 1)) + (Grid(2, 2),)*4
    base = list(Q[x].inputs) + [0]*14
    # Prediction at tick 6. Inject correct bit at 8. Restoring XOR at sites 9,10.
    base[8] |= y << 9
    base[9] |= 1 << 9
    base[10] |= 1 << 9
    links = [Wire(6, 8, 7, 9), Wire(8, 9, 11, 9), Wire(6, 8, 12, 9), Wire(10, 10, 13, 11)]
    for k in range(4):
        t, i = 14+2*k, 11+4*k
        # North returns to the gate. East carries to the next switch, or port 2.
        links += [Wire(t, i+2, t+1, 1 if k == 0 else 0),
                  Wire(t, i+1, t+1, i+4 if k < 3 else 2)]
    return Program(boards, tuple(base), tuple(links)).check()


def verify():
    programs = {(x, y): frame(x, y) for x, y in product(range(4), range(2))}
    assert len({p.links for p in programs.values()}) == 1
    successors = {}
    for s, phase in product(range(512), range(16)):
        old = s | sum(((phase >> k) & 1) << (11+4*k) for k in range(4))
        for (x, y), program in programs.items():
            tr = simulate(program, old)
            answer = (tr[6].active >> 8) & 1
            assert answer == (RULE[s] >> x) & 1
            assert (tr[10].active >> 10) & 1 == answer ^ y
            bits = tr[-1].bits
            assert not (bits & (1 << 9)) and not tr[-1].pending
            # Other selector sites have no path to their own origin. Only the
            # first-hop arrivals are copied, before the exits can affect them.
            now = bits & 511, sum(((bits >> (11+4*k)) & 1) << k for k in range(4))
            if answer == y:
                assert now == (s, phase)
            else:
                port = 1 if phase % 2 == 0 else 2 if phase == 15 else 0
                assert now == (MOVE[port][s], (phase+1) % 16)
                assert successors.setdefault((s, phase), now) == now
    return successors


def evaluate(step):
    hist = Counter()
    for start in step:
        z, found, visited = start, {}, set()
        while z not in visited:
            found.setdefault(RULE[z[0]], len(visited))
            visited.add(z)
            z = step[z]
        assert z == start and len(found) == 16
        hist.update(found.values())
        if start == (0, 0):
            print("blank: target -> first reached after this many errors", found)
    bound = max(hist)
    print("all starting phases: cases, max errors", sum(hist.values()), bound)
    runs = worst = errors = 0
    for s, target, order in product(range(512), range(16), permutations(range(4))):
        z = s, 0
        n = k = 0
        while RULE[z[0]] != target:
            x = order[n % 4]
            if ((RULE[z[0]] ^ target) >> x) & 1:
                z = step[z]
                k += 1
            n += 1
            assert n <= 4*bound
        worst = max(worst, n)
        errors = max(errors, k)
        runs += 1
    print("initial phase zero: runs, max presentations to reach target, max errors", runs, worst, errors)


if __name__ == "__main__":
    search()
    evaluate(verify())
