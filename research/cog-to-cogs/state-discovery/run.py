"""Frozen online comparison. Stdout is a deterministic JSON recording."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check():
    if not __debug__ or not sys.flags.isolated or not sys.flags.no_site:
        sys.exit("Run python3 -IBS run.py with assertions enabled")
    lock = json.loads((HERE/"lock.json").read_bytes())
    paths = {"archive/research/ca_routing/"+n for n in ("learn.py", "fabric.py")}
    paths.update("build/cog-to-cogs/state-discovery/"+n
                 for n in ("PLAN.md", "run.py", "tiles.py", "grade.py", "teachers.py"))
    paths.update(("research/cog-to-cogs/retention/behaviors.py",
                  "research/cog-to-cogs/generation/pulse.py",
                  "build/cog-to-cogs/hidden-consequence/results.json"))
    if paths != set(lock["inputs"]):
        sys.exit("Wrong inventory")
    for name in paths:
        if lock["inputs"][name] != digest(ROOT/name):
            sys.exit("Changed input: " + name)
    if digest(Path(sys.executable)) != lock["interpreters"].get(sys.version.split()[0]):
        sys.exit("Unregistered interpreter")


check()
sys.path.insert(0, str(HERE))
import tiles
import teachers
from grade import decode, measure


def probe(route, y, arity, xs):
    q = 0
    for x in xs:
        addr = q*arity+1+x
        q = route[addr] if addr < len(route) else 0
    return y[q]


def budget(arity, depth):
    n = 1
    pairs = increments = 0
    for _ in range(depth):
        n = 1+arity*n
        pairs += n*(n-1)//2
        increments += n*n.bit_length()
    return dict(answers=n-1, candidate_slots=n, difference_bits=n*(n-1)//2,
                routing_bits=n*(n+1)//2, comparison_calls=pairs, half_add_calls=increments)


def panel(tasks, arity, depth, mode):
    clean = mode == "clean"
    scores = [Counter() for _ in range(depth+1)]
    distribution = [Counter() for _ in scores]
    first_plateau = Counter()
    examples, named = {}, {}
    receipts = [sha256() for _ in scores]
    for begin in range(0, len(tasks), 1024):
        group = tasks[begin:begin+1024]
        lanes = len(group)
        labels = [teachers.observe(key, arity, depth+1) for _, key in group]
        inputs = teachers.present(labels, arity, depth)
        prior = [()] * lanes
        stopped = set()
        for d, (y, diff), rows, count in tiles.stream(arity, inputs, depth, (1 << lanes)-1, mode):
            routes = decode(rows, count, lanes)
            for lane, (name, key) in enumerate(group):
                route = routes[lane]
                stored = bytes((pulse >> lane) & 1 for pulse in y)
                assert stored == labels[lane][:len(route)]
                actual = len(key)//(arity+1)
                stats, selected, detail = measure(key, labels[lane], route, arity, d,
                                                  prior[lane], clean, d == depth, stored)
                scores[d].update(stats)
                distribution[d][str(len(selected))] += 1
                receipts[d].update(bytes([len(key)])+key+struct.pack("<%dH" % len(route), *route))
                wrong = detail["first_error"]
                if d and lane not in stopped and len(selected) == len(prior[lane]):
                    stopped.add(lane)
                    first_plateau["stopped"] += 1
                    first_plateau["exact"] += wrong is None
                    first_plateau["wrong"] += wrong is not None
                    first_plateau["undercounted"] += len(selected) < actual
                    first_plateau["at_depth_%d" % d] += 1
                prior[lane] = selected
                if wrong is not None and len(selected) == actual:
                    examples.setdefault("right_count_wrong_rule", dict(
                        teacher=key.hex(), depth=d, count=actual, word=wrong))
                if name:
                    if name.startswith("period"):
                        symbol, n = int(name[-1]), 5
                    else:
                        symbol, n = 0, 11
                    detail["probe"] = probe(route, stored, arity, [symbol]*n)
                    item = named.setdefault(name, dict(true_states=actual, layers=[]))
                    item["layers"].append(detail)
    return dict(tasks=len(tasks), arity=arity, depth=depth, mode=mode, budget=budget(arity, depth),
                actual_states=dict(Counter(str(len(k)//(arity+1)) for _, k in tasks)),
                scores=scores, counts=distribution, first_plateau=first_plateau, examples=examples,
                named=named, route_sha256=[r.hexdigest() for r in receipts])


def interventions():
    key = teachers.threshold(8)
    truth = teachers.observe(key, 2, 8)
    assert sum(truth) == 1 and truth[255]
    arms, reference = {}, None
    for arm in ("clean", "silence", "cut", "one_cut"):
        observed = bytes(len(truth)) if arm == "silence" else truth
        inputs = teachers.present([observed], 2, 8)
        mode = "clean" if arm == "silence" else arm
        for d, (y, diff), rows, count in tiles.stream(2, inputs, 8, 1, mode):
            if d == 7:
                assert sum(count) == 1 and not any(any(row) for row in diff)
        route, = decode(rows, count, 1)
        assert bytes(y) == observed
        stats, selected, detail = measure(key, truth, route, 2, 8, (0,), arm == "clean",
                                           False, observed)
        pairs = {(i, j) for i, row in enumerate(diff) for j, v in enumerate(row) if v}
        if reference is None:
            reference = (pairs, route)
        arms[arm] = dict(**detail, active_differences=len(pairs),
                         changed_differences=len(reference[0] ^ pairs),
                         changed_routes=sum(u != v for u, v in zip(route, reference[1])),
                         unselected_reached=stats["unsupported_routes"],
                         adjacent_zero_pairs=[diff[2**j-1][2**(j-1)-1] for j in range(1, 9)],
                         probe=probe(route, y, 2, [0]*8))
    return arms


def run():
    local = tiles.certify()
    binary = teachers.census()
    full = panel(binary, 2, 6, "clean")
    cut = panel(binary, 2, 6, "cut")
    historical = teachers.historical()
    old = panel(historical[:585], 4, 5, "clean")
    rings = panel(historical[585:], 4, 5, "clean")
    extra = panel(teachers.larger(), 2, 10, "clean")
    data = json.loads((ROOT/"build/cog-to-cogs/hidden-consequence/results.json").read_bytes())
    previous = data["outside"]
    assert previous["equal_lessons"] == 340 and previous["prediction"] == [1, 1]
    assert previous["truth"] == [1, 0]
    return dict(lock_sha256=digest(HERE/"lock.json"), cells=local, census=full,
                cut=cut, historical=old, periodic=rings, previous=previous,
                extended=extra, interventions=interventions())


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("Usage: python3 -IBS run.py")
    print(json.dumps(run(), sort_keys=True, indent=2))
