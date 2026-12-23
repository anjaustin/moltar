"""Recount without the calibration model, routing code, BFS or trial simulator."""
from collections import Counter, defaultdict
from itertools import permutations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"archive/research/ca_routing"))
from fabric import Grid, gate
from test_changes import by_order

COMMANDS = tuple(permutations(range(3)))
ALL = tuple(range(6))
STATES = range(256)


def direct():
    """Read by ordered arrival sets. Settle by counts, independent of the tick engine."""
    g = Grid(3, 3)
    tests = [gate(a, b) for b in (0, 1) for a in (0, 1)]
    answers = [sum(((by_order(q, s).times[8] >> 6) & 1) << i for i, q in enumerate(tests))
               for s in range(512)]
    # The northeast switch has no internal exit. Removing its bit preserves behavior.
    assert answers[:256] == answers[256:]
    actions = []
    for p in range(3):
        visits = tuple(int(i == p) for i in range(6))
        successors = [g.settle_counts(s, visits) % 256 for s in range(512)]
        assert successors[:256] == successors[256:]
        actions.append(successors[:256])
    # Enumerate all unordered pulse multisets in increasing size until every
    # rule has a witness. No shortest-path algorithm is used in this recount.
    prices = []
    for s in STATES:
        first = {}
        n = 0
        while len(first) < 16:
            for a in range(n+1):
                for b in range(n+1-a):
                    t = g.settle_counts(s, (a, b, n-a-b, 0, 0, 0))
                    first.setdefault(answers[t], n)
            n += 1
        prices.append(first)
    return answers[:256], actions, prices


def restricted(answers, actions):
    count = lambda mask: bin(mask).count("1")
    conditions = {"strict": lambda a, b: count(b) < count(a),
                  "preserve": lambda a, b: (a | b) == a,
                  "nonincrease": lambda a, b: count(b) <= count(a)}
    result = {}
    for name, acceptable in conditions.items():
        reachable = depth = 0
        for target in range(16):
            misses = [target ^ value for value in answers]
            solved = {s for s in STATES if misses[s] == 0}
            steps = 0
            while True:
                new = {s for s in STATES if s not in solved and
                       any(a[s] in solved and acceptable(misses[s], misses[a[s]]) for a in actions)}
                if not new:
                    break
                solved |= new
                steps += 1
            reachable += 2*len(solved)
            depth = max(depth, steps)
        result[name] = dict(reachable=reachable, worst=depth)
    return result


def by_history(answers, actions, prices, wiring):
    """Branch on observed answers. Advance whole sets of actual trials in lockstep."""
    results = {w: {} for w in wiring}
    roots = defaultdict(list)
    for w, s in product(wiring, STATES):
        roots[answers[s]].append((w, s, s))  # initial field travels along only for scoring
    for goal in range(16):
        stack = [(r, 0, bucket) for r, bucket in roots.items()]
        while stack:
            current, steps, cases = stack.pop()
            if current == goal:
                left = tuple(sorted({w for w, start, now in cases}))
                for w, start, now in cases:
                    results[w][goal, start] = (steps, left)
                continue
            ranks = []
            for cmd in range(3):
                costs = [prices[actions[COMMANDS[w][cmd]][now]][goal] for w, _, now in cases]
                ranks.append((min(costs), sum(costs)))
            cmd = ranks.index(min(ranks))
            split = defaultdict(list)
            for w, start, now in cases:
                nxt = actions[COMMANDS[w][cmd]][now]
                split[answers[nxt]].append((w, start, nxt))
            stack.extend((r, steps+1, branch) for r, branch in split.items())
    assert all(len(series) == 4096 for series in results.values())
    return results


def check():
    expected = json.loads((HERE/"results.json").read_bytes())
    answers, actions, prices = direct()
    geometry = expected["geometry"]
    costs = Counter(n for row in prices for n in row.values())
    assert {str(k): 2*v for k, v in costs.items()} == geometry["unrestricted"]["histogram"]
    for key, result in restricted(answers, actions).items():
        assert result == geometry[key]
    outcomes = by_history(answers, actions, prices, ALL)
    known = by_history(answers, actions, prices, (0,))
    for name, runs in (("tracking", outcomes), ("known", known)):
        row = expected["routing"][name]
        all_runs = [v for data in runs.values() for v in data.values()]
        assert 2*sum(n for n, _ in all_runs) == row["changes_including_failures"]
        assert max(n for n, _ in all_runs) == row["max_changes"]
        counts = Counter(str(len(left)) for n, left in all_runs)
        assert {k: 2*v for k, v in counts.items()} == row["remaining_wirings"]
    # Each low-eight-bit task occurs twice in the original. Cartesian pairs
    # therefore have multiplicity four before weighting by the first history.
    freq = {w: Counter(left for n, left in series.values()) for w, series in outcomes.items()}
    diff = Counter()
    for prior in sorted(set().union(*freq.values())):
        second = by_history(answers, actions, prices, prior)
        for w, series in second.items():
            deltas = Counter(outcomes[w][key][0]-n for key, (n, _) in series.items())
            for amount, multiplicity in deltas.items():
                diff[amount] += 4*freq[w][prior]*multiplicity
    results = expected["transfer"]["totals"]
    assert sum(diff.values()) == 6*8192**2
    assert diff[0] == results["equal"]
    for sign, label, cost in ((1, "cheaper", "saved"), (-1, "dearer", "extra")):
        assert sum(n for d, n in diff.items() if sign*d > 0) == results[label]
        assert sum(n*abs(d) for d, n in diff.items() if sign*d > 0) == results[cost]
    return sum(diff.values()), sum(k*v for k, v in diff.items())


if __name__ == "__main__":
    if not __debug__:
        sys.exit("assertions required")
    pairs, gain = check()
    print(f"{pairs} pairs, {gain} fewer changes on the second task")
