"""Exhaust the correction panels. Outputs one deterministic JSON record, no writes."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]/"archive/research/ca_routing"))
from fabric import Grid, gate
from routing import Graph, Router, UNKNOWN, WIRES, calibrate, minimize
import bounds

GRID = Grid(3, 3)
FIELDS = range(512)
GOALS = range(16)
READS = tuple(gate(x & 1, x >> 1) for x in range(4))


def check():
    for line in (HERE/"inputs.sha256").read_text().splitlines():
        expected, name = line.split()
        if sha256((HERE/name).read_bytes()).hexdigest() != expected:
            raise ValueError("changed input: "+name)


def read(field):
    return sum(q.query(field) << x for x, q in enumerate(READS))


def environment():
    output = tuple(map(read, FIELDS))
    moves = {p: tuple(GRID.walk(s, p)[0] for s in FIELDS) for p in sorted(set(GRID.ports))}
    return Graph(output, tuple(zip(*(moves[p] for p in range(3))))), moves


def model_from_experiment(physical):
    field, visits, commands = 0, [], Counter()

    def observe():
        visits.append(field)  # Audit only. The learner sees just the four answers.
        return read(field)

    def apply(port):
        nonlocal field
        commands[port] += 1
        field = GRID.walk(field, port)[0]

    raw = calibrate(observe, apply)
    model, groups, sizes = minimize(raw)
    # Only now open the hidden field log. Do not pass the projection to the router.
    assert field == 0 and set(visits) == set(FIELDS)
    projection = {}
    for s, group in zip(visits, groups):
        assert projection.setdefault(s, group) == group
    for s, row in enumerate(physical.move):
        k = projection[s]
        assert physical.output[s] == model.output[k]
        assert tuple(projection[t] for t in row) == model.move[k]
    stats = dict(reads=4*len(visits), pulses=sum(commands.values()), ports=commands,
                 partitions=sizes, states=len(model.output), visited=len(projection),
                 class_sizes=Counter(Counter(projection.values()).values()))
    return model, stats


class Trial(NamedTuple):
    moves: int
    status: str
    remaining: tuple


def run(world, router, actual, initial, goal, prior, forget=False, trace=None):
    """Only the environment uses actual and initial. All stopping checks use observations."""
    s, y = initial, world.output[initial]
    candidates = router.start(y, prior)
    moves, seen = 0, set()
    while y != goal:
        if forget:
            candidates = router.start(y, prior)
            if s in seen:  # Auditor only: a deterministic repeated state certifies a cycle.
                return Trial(moves, "cycle", ())
            seen.add(s)
        cmd, branches = router.decide(candidates, goal)
        s = world.move[s][WIRES[actual][cmd]]
        y = world.output[s]
        moves += 1
        following = branches.get(y, ())
        if trace is not None:
            trace.append((cmd, y, len(following)))
        if not following:
            return Trial(moves, "exact_surprise" if y == goal else "contradiction", ())
        # If no hypotheses fell away, one of the closest possibilities got closer.
        if len(following) == len(candidates):
            assert len(branches) == 1
        else:
            assert len(following) < len(candidates)
        candidates = following
    return Trial(moves, "exact", tuple(sorted({w for w, _ in candidates})))


def panel(world, router, actual, prior, forget=False):
    return [run(world, router, actual, s, g, prior, forget)
            for g, s in product(GOALS, FIELDS)]


def summarize(trials):
    status = Counter(t.status for t in trials)
    n = sum(status.values())
    moves = sum(t.moves for t in trials)
    report = dict(cases=n, status=status, changes_including_failures=moves, probes=4*(moves+n),
                  max_changes=max(t.moves for t in trials))
    if status["exact"] == n:
        report["remaining_wirings"] = Counter(len(t.remaining) for t in trials)
    return report


def transfer(world, router, first):
    """Group the first tasks by surviving wiring set. Cross each with all second tasks."""
    counts = Counter(cheaper=0, equal=0, dearer=0, unsolved=0,
                     saved=0, extra=0, fresh=0, carried=0)
    loss = None
    for actual, fresh in enumerate(first):
        frequencies = Counter(t.remaining for t in fresh)
        assert all(actual in prior for prior in frequencies)
        for prior, weight in sorted(frequencies.items()):
            second = fresh if prior == UNKNOWN else panel(world, router, actual, prior)
            for j, (a, b) in enumerate(zip(fresh, second)):
                if a.status != "exact" or b.status != "exact":
                    counts["unsolved"] += weight
                    continue
                counts["fresh"] += weight*a.moves
                counts["carried"] += weight*b.moves
                delta = a.moves-b.moves
                if delta > 0:
                    counts["cheaper"] += weight
                    counts["saved"] += weight*delta
                elif delta < 0:
                    counts["dearer"] += weight
                    counts["extra"] -= weight*delta
                    if loss is None:
                        i = next(i for i, t in enumerate(fresh) if t.remaining == prior)
                        loss = dict(wiring=actual, retained=prior, first=divmod(i, 512),
                                    second=divmod(j, 512), fresh=a.moves, carried=b.moves)
                else:
                    counts["equal"] += weight
    assert sum(counts[k] for k in ("cheaper", "equal", "dearer", "unsolved")) == 6*8192**2
    assert counts["fresh"]-counts["carried"] == counts["saved"]-counts["extra"]
    return dict(totals=counts, loss=loss)


def analyze():
    check()
    world, moves = environment()
    model, calibration = model_from_experiment(world)
    router = Router(model)
    known = panel(world, router, 0, (0,))
    unknown = [panel(world, router, w, UNKNOWN) for w in UNKNOWN]
    tracked = summarize([t for trials in unknown for t in trials])
    results = dict(known=summarize(known), tracking=tracked,
                   known_forget=summarize(panel(world, router, 0, (0,), True)),
                   unknown_forget=summarize([t for w in UNKNOWN
                                             for t in panel(world, router, w, UNKNOWN, True)]),
                   stale_changed=summarize([t for w in UNKNOWN[1:]
                                            for t in panel(world, router, w, (0,))]))
    return dict(ports=bounds.access(sorted(moves), moves, world.output),
                blind=bounds.blind(sorted(moves), moves, world.output),
                geometry=bounds.geometry(world), calibration=calibration, routing=results,
                transfer=transfer(world, router, unknown))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        sys.exit("usage: python3 -IBS compare.py")
    print(json.dumps(analyze(), sort_keys=True, indent=2))
