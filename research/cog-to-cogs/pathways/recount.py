"""External auditor. Reconstruct every trial without importing the circuit or its engines."""
from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"archive/research/ca_routing"))
from fabric import Grid, gate
from test_changes import by_order

W = list(permutations((0, 1, 2)))
SWAPPED = [W.index(tuple({0: 1, 1: 0, 2: 2}[x] for x in row)) for row in W]


def physical():
    """Use ordered arrivals and isolated visit counts on actual nine-bit fields."""
    board = Grid(3, 3)
    questions = [gate(i % 2, i//2) for i in range(4)]
    rules, jumps = [], []
    for s in range(512):
        visits = [by_order(q, s) for q in questions]
        assert all(t.final == s for t in visits)
        rules.append(sum(((t.times[8] >> 6) & 1) << i for i, t in enumerate(visits)))
        jumps.append(tuple(board.settle_counts(s, tuple(int(k == p) for k in range(6)))
                           for p in range(3)))
    # Forward search from each field until the first occurrence of every target.
    cost = []
    for start in range(512):
        work = deque([(start, 0)])
        visited = {start}
        first = {}
        while len(first) < 16:
            s, d = work.popleft()
            first.setdefault(rules[s], d)
            for t in jumps[s]:
                if t not in visited:
                    visited.add(t)
                    work.append((t, d+1))
        cost.append(first)
    return rules, jumps, cost


class Audit:
    def __init__(self):
        self.out, self.step, self.d = physical()
        self.consider = lru_cache(32768)(self._consider)
        self.open = lru_cache(128)(self._open)

    def _open(self, allowed):
        return tuple((w, s) for w in range(6) if (1 << w) & allowed for s in range(512))

    def _consider(self, predicted, observation, goal):
        live = [(w, s) for w, s in predicted if self.out[s] == observation]
        mask = sum(1 << w for w in {w for w, _ in live})
        if not live or observation == goal:
            return mask, 0, 0, ()
        # No count coordinates or wave simulation. Look up the shortest
        # continuation of each possible physical successor, then order pairs.
        radius, cmd = min((self.d[self.step[s][p]][goal]+1, c)
                          for w, s in live for c, p in enumerate(W[w]))
        return mask, cmd+1, radius, tuple((w, self.step[s][W[w][cmd]]) for w, s in live)

    def trial(self, w, start, goal, allowed=63, forget=False, donor=None, blank=False):
        possibilities = self.open(allowed)
        s, trace, seen = start, bytearray(), set()
        while True:
            y = self.out[s]
            if blank:
                return bytes((y, 0, 63 if y == 0 else 0, 0))
            measured = y if donor is None else donor[min(len(trace), len(donor)-4)]
            mask, action, steps, later = self.consider(possibilities, measured, goal)
            if y == goal or not action:
                trace.extend((y, 0, mask, 0))
                break
            if forget:
                if s in seen:
                    trace.extend((y, 4, mask, 0))
                    break
                seen.add(s)
            else:
                possibilities = later
            trace.extend((y, action, mask, steps))
            s = self.step[s][W[w][action-1]]
        return bytes(trace)


def check():
    audit = Audit()
    fresh = {(w, g, s): audit.trial(w, s, g) for w, g, s in product(range(6), range(16), range(512))}
    expected = json.loads((HERE/"results.json").read_bytes())
    counts = {}
    for name, reported in expected["panels"].items():
        digest = sha256()
        statuses, gains = Counter(), Counter()
        cost = visits = 0
        for prior, g, s in product(range(1 if name in ("known", "forget_known") else 6),
                                   range(16), range(512)):
            w = SWAPPED[prior] if name == "exchanged" else prior
            normal = fresh[w, g, s]
            if name == "hidden":
                t = normal
            elif name == "other":
                t = audit.trial(w, s, g, donor=fresh[SWAPPED[w], g, s])
            elif name in ("reuse", "exchanged"):
                t = audit.trial(w, s, g, allowed=fresh[prior, 0, 0][-2])
                if t[-4] != g or normal[-4] != g:
                    gains["unsolved"] += 1
                else:
                    diff = (len(t)-len(normal))//4
                    gains["equal" if not diff else "dearer" if diff > 0 else "cheaper"] += 1
                    gains["extra" if diff > 0 else "saved"] += abs(diff)
            else:
                assert name in ("known", "forget_known", "forget_hidden", "no_map")
                t = audit.trial(w, s, g, allowed=1 if name.endswith("known") else 63,
                                forget=name.startswith("forget"), blank=name == "no_map")
            digest.update(len(t).to_bytes(4, "little")+t)
            cost += len(t)//4-1
            visits += len(t)//4
            statuses["exact" if t[-4] == g else "cycle" if t[-3] == 4 else
                     "contradiction" if not t[-2] else "silent"] += 1
        assert digest.hexdigest() == reported["traces_sha256"], name
        assert statuses == reported["status"]
        assert cost == reported["totals"]["changes"] and 4*visits == reported["totals"]["probes"]
        if gains:
            assert all(gains[k] == n for k, n in reported["vs_fresh"]["counts"].items())
        counts[name] = visits
    return counts


if __name__ == "__main__":
    if not __debug__:
        sys.exit("assertions required")
    result = check()
    print(result, "observations:", sum(result.values()))
