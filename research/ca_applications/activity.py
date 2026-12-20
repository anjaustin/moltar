"""Measure activity under identical queries as the fixture rules out pins.

No query program is given a list of survivors. The only changing input
between runs of each program is the drained state of the training circuit.
"""

from functools import reduce
from itertools import permutations, product
from operator import or_
from typing import NamedTuple

from events import Program, count, require, simulate
from fixture import DRIVES, PINS, SIZE, layout, questions, run, validate_answers
from identify import reduction


def direct():
    """A singleton hypothesis can take its input bit straight to W twice.

    The first north departure means "input present and still eligible".
    The second visit restores W. Link timing never consults the state.
    """
    base, links, taps = [], [], []
    for x in range(256):
        for word in (x, x ^ 255):
            drive = sum(1 << (5*j+1) for j, pin in enumerate(PINS) if word & pin)
            start = len(base)
            tap = reduction(8, start+1, links)
            taps.append(tap)
            base.extend([drive, drive]+[0]*(tap[0]-start-1))
    return Program(layout(4)[0].boards, tuple(base), tuple(links)).check(), taps


def cost(live):
    """Independent count for a full sweep through x and ~x for every byte x."""
    def fires(mask):
        return 512-(512 >> count(mask & live))

    total = 0
    for span in (1, 2, 4):
        for first in range(0, 8, 2*span):
            left = ((1 << span)-1) << first
            right = left << span
            total += 2*fires(left)+2*fires(right)+fires(left | right)
    return total


class Reading(NamedTuple):
    sites: int
    flips: int
    tree_sites: int
    tree_flips: int
    copies_fired: int


def measure(system, state, live):
    p, taps = system
    trace = simulate(p, state)
    validate_answers(taps, trace, state, live)
    union = reduce(or_, (step.active for step in trace))
    require(union >> SIZE == 0, "teacher active during query")
    flips = sum(count(step.active) for step in trace)
    tree = sum(count(step.active >> 40) for step in trace)
    copies = sum((trace[w.tick].active >> w.site) & 1 for w in p.links)
    require(tree == cost(live), "tree disagrees with independent activity law")
    return Reading(count(union), flips, count(union >> 40), tree, copies)


def all_subsets(system):
    """Intervention: set records and working copies directly, before a sweep."""
    p, taps = system
    require(len(p.base) % 256 == 0, "irregular pair length")
    stride = len(p.base)//256
    costs = []
    for live in range(256):
        state = sum(3 << (5*j) for j, pin in enumerate(PINS) if not pin & live)
        trace = simulate(p, state)
        validate_answers(taps, trace, state, live)
        pairs = [sum(count(s.active >> 40) for s in trace[i:i+stride])
                 for i in range(0, len(trace), stride)]
        require(sum(pairs) == cost(live), "cost law for synthetic subset")
        costs.append(pairs)
    saved = []
    for live in range(256):
        for pin in PINS:
            if live & pin:
                saved.extend(a-b for a, b in zip(costs[live], costs[live ^ pin]))
    require(min(saved) > 0, "elimination failed to reduce paired activity")
    print("synthetic single removals × queries, min/max flips saved:", len(saved), min(saved), max(saved))


def verify():
    for name, system in (("original", questions()), ("direct", direct())):
        p = system[0]
        print(name, "ticks, launches, scheduled copies:",
              len(p.base), sum(count(x) for x in p.base), len(p.links))
        results = {}
        for n in range(5):
            for votes in product((0, 1), repeat=n):
                _, state, live, _ = run(tuple((b,)*3 for b in votes))
                observed = measure(system, state, live)
                require(results.setdefault(count(live), observed) == observed, "prefix asymmetry")
        print("survivors:", results)

    # Every order of the original three distinguishing probes. Observe both
    # partial calibrations; the fourth (check) pattern always stays last.
    system = direct()
    scores = {}
    for order in permutations(DRIVES[:3]):
        partial = []
        for n in (1, 2):
            readings = set()
            for labels in product((0, 1), repeat=n):
                groups = tuple((b,)*3 for b in labels)
                _, state, live, _ = run(groups, drives=order+(DRIVES[-1],))
                expected = sum(pin for pin in PINS if all(bool(pin & d) == y for d, y in zip(order, labels)))
                require(live == expected and count(live) == 8 >> n, "wrong probe partition")
                readings.add(measure(system, state, live))
            require(len(readings) == 1, "probe result affects cost")
            partial.append(readings.pop().tree_flips)
        scores[bytes(order).hex()] = tuple(partial)
    print("tree flips after 1, 2 lessons:", scores)
    for k in (4, 2):
        possible = [cost(s) for s in range(256) if count(s) == k]
        print(k, "survivors: theoretical min/max", min(possible), max(possible))
        i = 0 if k == 4 else 1
        require(scores["f0ccaa"][i] == min(possible) and scores["aaccf0"][i] == max(possible),
                "order failed to attain extrema")
    all_subsets(system)


if __name__ == "__main__":
    verify()
