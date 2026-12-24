"""After scoring, trace the mass of new targets on unseen known-unit pairs."""
from collections import Counter
from contextlib import ExitStack
from math import isclose
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import Reader, Sequence, checkpoint, route
from observe import FORCED
from record import parts, read


def trace(tape, base, out, rows, prompts, pairs):
    reader = Reader(tape, base/"run")
    policies = dict(zip(FORCED, [*reader.gates[:2], checkpoint(base/"one")[2][1]], strict=True))
    tree = reader.words
    # Independently recover depth zero with both kinds of row boundary.
    edges = set(pairs)
    prev = 0
    for y in memoryview((tape/"train.bin").read_bytes()).cast("I"):
        if not prev or not y:
            edges.add((prev, y))
        prev = y
    base_counts = Counter(y for _, y in edges)
    assert base_counts == tree.frequency and len(edges) == len(tree.base)
    groups = {arm: Counter() for arm in FORCED}
    worst = {arm: 0. for arm in FORCED}
    affected = set()
    with ExitStack() as stack:
        logs = {arm: stack.enter_context((out/f"{arm}-forced.bin").open("rb")) for arm in FORCED}
        for i, raw in enumerate(rows, 1):
            prefix = Sequence()
            for j, text in enumerate([*parts(raw), None]):
                observed = {}
                for arm, f in logs.items():
                    read(f)
                    observed[arm], = struct.unpack("<d", f.read(8))
                x, y = prefix.units[-1], reader.ids.get(text, text)
                if (i in prompts and j >= prompts[i][1] and isinstance(x, int) and
                        isinstance(y, int) and y and (x, y) not in pairs and y not in prefix.positions):
                    affected.add(i)
                    offers = list(tree.offers(prefix.units))
                    for arm, gates in policies.items():
                        refs = () if arm == "corpus" else prefix
                        steps = list(route(offers, prefix, gates, refs, arm == "single"))
                        d, node, count, key, a, b = steps[-1]
                        assert d == node == 0 and count == len(edges)
                        # No earlier address can emit y. The entire
                        # prefix-dependent factor is shared by every
                        # alternative meeting these same conditions.
                        passed = 1.
                        for _, _, _, _, take, skip in steps[:-1]:
                            passed *= (skip+1)/(take+skip+2)
                        mix = ((a+1)*base_counts[y]/count + (b+1)*reader.spelled(text))/(a+b+2)
                        expected = passed*mix
                        assert isclose(expected, observed[arm], rel_tol=1e-12)
                        worst[arm] = max(worst[arm], abs(expected/observed[arm]-1))
                        groups[arm][key] += 1
                prefix.append(y)
        assert all(not f.read(1) for f in logs.values())
    reader.spelled.cache_clear()
    return dict(rows=len(affected), base_pairs=len(edges), largest_relative_difference=worst,
                gates={arm: [dict(key=k, positions=n, take=policies[arm][k][0],
                                  passed=policies[arm][k][1], private_peer=bool(k & (1 << 19)))
                             for k, n in sorted(counts.items())] for arm, counts in groups.items()})
