"""Recount *all* binary minimum completions without the learner or table search.

Enumerate partitions of the seven non-leaf histories. For each compatible
coloring count choices of destinations directly by the number of states
with the required color. A state reached only at a leaf is necessary only
for a missing color; its two outgoing edges are unconstrained.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def partitions(prefix=(0,)):
    if len(prefix) == 7:
        yield prefix
        return
    for label in range(max(prefix)+2):
        yield from partitions(prefix+(label,))


def recount():
    best, ways = [16]*16384, [0]*16384
    valid = 0
    for states in partitions():
        fixed = {}
        for i in range(1, 7):
            parent, bit = divmod(i-1, 2)
            if fixed.setdefault((states[parent], bit), states[i]) != states[i]:
                break
        else:
            valid += 1
            n = max(states)+1
            # The last eight observations constrain at most eight addresses.
            # Several observations can constrain the very same address.
            masks = Counter()
            for i in range(7, 15):
                parent, bit = divmod(i-1, 2)
                masks[states[parent], bit] |= 1 << (i-1)
            free = [mask for edge, mask in masks.items() if edge not in fixed]
            assert len(fixed)+len(free) == 2*n
            for extra in product((0, 1), repeat=n-1):
                colors = (0,)+extra
                ones = sum(colors)
                head = sum(colors[q] << i for i, q in enumerate(states[1:]))
                for edge, target in fixed.items():
                    if colors[target]:
                        head |= masks[edge]
                # Choose a color per as-yet unassigned transition, *not* a
                # specific target. All choices of that color are interchangeable
                # for the observations, but count separately as completions.
                for bits in product((0, 1), repeat=len(free)):
                    tree = head | sum(bit*mask for bit, mask in zip(bits, free))
                    k = sum(bits)
                    new = int(k > 0 and ones == 0)
                    m = n + new
                    choices = (ones+new)**k * (n-ones)**(len(free)-k) * m**(2*new)
                    if m < best[tree]:
                        best[tree], ways[tree] = m, 0
                    if m == best[tree]:
                        ways[tree] += choices
    assert min(ways) > 0
    digest = sha256()
    for tree, (m, count) in enumerate(zip(best, ways)):
        digest.update(f"{tree} {m} {count}\n".encode())
    return dict(consistent_partitions=valid, trees=len(best), completions=sum(ways),
                ambiguous=sum(n > 1 for n in ways), sha256=digest.hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    result = recount()
    raw = Path(__file__).with_name("trees.json").read_bytes()
    assert sha256(raw).hexdigest() == "db64d078b7620b1a4a9e4994fe38b89e4c6b345d3d5d5b6e94bbb4824e5bca68"
    oracle = json.loads(raw)["binary"]["oracle"]
    assert result["sha256"] == oracle["sha256"]
    assert result["completions"] == sum(oracle["completions"].values())
    assert result["ambiguous"] == sum(oracle["ambiguous"].values())
    print(json.dumps(result, sort_keys=True, indent=2))
