"""Teacher internals are available to the environment and to the grader only."""
from itertools import product
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"research/cog-to-cogs/retention"))
from behaviors import canonical


def machine(outputs, edges):
    return bytes(v for y, row in canonical(tuple(edges), tuple(outputs)) for v in (y, *row))


def census():
    keys = set()
    for moves in product(range(4), repeat=8):
        edges = tuple(zip(moves[::2], moves[1::2]))
        for other in product((0, 1), repeat=3):
            keys.add(machine((0,)+other, edges))
    return [(None, key) for key in sorted(keys)]


def historical():
    data = json.loads((ROOT/"build/cog-to-cogs/hidden-consequence/results.json").read_bytes())
    panel = [(None, bytes.fromhex(k)) for k in sorted(data["records"])]
    assert len(panel) == 585
    for x in range(4):
        for n in (3, 4):
            edges = [tuple((s+1) % n if i == x else s for i in range(4)) for s in range(n)]
            key = machine([int(s == 2) for s in range(n)], edges)
            panel.append(("period%d_port%d" % (n, x), key))
    return panel


def threshold(d):
    return machine([0]*d+[1], [(min(d, i+1), i) for i in range(d+1)])


def larger():
    tasks = [("constant", machine([0], [(0, 0)]))]
    tasks.extend(("threshold%d" % d, threshold(d)) for d in range(1, 12))
    for k in range(1, 7):
        states = range(1 << k)
        key = machine([s >> (k-1) for s in states],
                      [((2*s) % len(states), (2*s+1) % len(states)) for s in states])
        assert len(key)//3 == len(states)
        tasks.append(("lag%d" % k, key))
    return tasks


def observe(key, arity, depth):
    # All final replies in breadth-first order, including the initial answer.
    states, begin = [0], 0
    for _ in range(depth):
        following = len(states)
        for s in states[begin:]:
            i = (arity+1)*s+1
            states.extend(key[i:i+arity])
        begin = following
    return bytes(key[(arity+1)*s] for s in states)


def present(labels, arity, depth):
    """One bit per independent run at each port. No target size or state goes in."""
    start = 1
    for d in range(1, depth+1):
        end = start + arity**d
        yield [sum(z[i] << k for k, z in enumerate(labels)) for i in range(start, end)]
        start = end
