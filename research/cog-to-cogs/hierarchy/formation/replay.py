"""Check every selected cut by between-group variance and recode paths backwards."""
from collections import Counter, defaultdict
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import HERE, ITEM, check, digest, load, save


def path(tree, x):
    node = 1
    address = 0
    depth = 0
    while node in tree:
        field, cut = tree[node]
        bit = int(not x[field] <= cut)
        # The first answer is the low bit here, the high bit in the run.
        address |= bit << depth
        node = node*2+bit
        depth += 1
    assert depth <= 4
    return node, address


def verify_node(node, groups, tree, order, depth, summary):
    if len(groups) < 2 or depth == len(order):
        assert node not in tree
        return
    level = order[depth]
    best = None
    for j in range(8):
        values = defaultdict(Counter)
        for x, counts in groups:
            values[x[j]].update(counts)
        if len(values) == 1:
            continue
        bins = {}
        for value, tally in values.items():
            if level:
                bins[value] = [sum(n for k, n in tally.items() if k < level),
                               sum(n for k, n in tally.items() if k >= level)]
            else:
                bins[value] = [tally[k] for k in range(5)]
        left = [0]*len(next(iter(bins.values())))
        right = list(map(sum, zip(*bins.values())))
        for v in sorted(bins)[:-1]:
            for k, n in enumerate(bins[v]):
                left[k] += n
                right[k] -= n
            a, b = sum(left), sum(right)
            num = sum((b*u-a*w)**2 for u, w in zip(left, right))
            den = a*b*(a+b)
            tie = (min(a, b), -j, -v)
            if best is None or (num*best[1], tie) > (best[0]*den, best[2]):
                best = num, den, tie
            summary["cuts"] += 1
    field, cut = tree[node]
    assert (-field, -cut) == best[2][1:]
    summary["splits"] += 1
    summary["zero_gain"] += best[0] == 0
    for branch in (0, 1):
        subset = [(x, c) for x, c in groups if (x[field] > cut) == branch]
        assert subset
        verify_node(2*node+branch, subset, tree, order, depth+1, summary)


def verify(dest, output):
    src = dest/"partition.json"
    run = load(src)
    assert check(dest) == run["inputs"] and digest(HERE/"partition.py") == run["reader"]
    cases = list(ITEM.iter_unpack((dest/"cases.bin").read_bytes()))
    prior, totals, vocabulary = defaultdict(Counter), Counter(), Counter()
    errors = []
    offset = 0
    for block in run["blocks"]:
        assert offset == block["earlier_cases"] == sum(vocabulary.values())
        end = offset+block["scored"]
        assert all(block["after"] < c[0] <= block["through"] for c in cases[offset:end])
        for name, order in run["orders"].items():
            tree = {int(k): v for k, v in block["partition"][name]["nodes"].items()}
            verify_node(1, list(prior.items()), tree, order, 0, totals)
            labels = {}
            times, words = defaultdict(Counter), defaultdict(Counter)
            for c in cases[:offset]:
                old, code = path(tree, c[1:9])
                assert labels.setdefault(code, old) == old
                times[code][c[10]] += 1
                words[code][c[9]] += 1
            assert not offset or len(labels) == len(set(labels.values())) == len(tree)+1
            expected = {k: [] for k in block["bits"][name]}
            sizes = {k: sum(v.values()) for k, v in times.items()}
            for c in cases[offset:end]:
                y, outcome, v = c[9:]
                old, code = path(tree, c[1:9])
                assert labels.get(code, 1) == old
                bins, counts = times[code], words[code]
                n, d = sizes.get(code, 0), len(counts)
                p = (bins[outcome]+(1 if outcome == 4 else 0.25))/(n+2)
                immediate = (bins[4]+1)/(n+2)
                base = (vocabulary[y]+1)/(offset+v)
                literal = base if not n else counts[y]/(n+d)+base*(d/(n+d))
                expected["first_hit"].append(-log2(p))
                expected["now"].append(-log2(immediate if outcome == 4 else 1-immediate))
                expected["literal"].append(-log2(literal))
                totals["reversed_paths"] += 1
            for k, losses in expected.items():
                diff = abs(fsum(losses)-block["bits"][name][k])
                assert diff < 1e-8
                errors.append(diff)
        for c in cases[offset:end]:
            prior[c[1:9]][c[10]] += 1
            vocabulary[c[9]] += 1
        offset = end
    assert len(cases) == offset == run["cases"]
    assert totals["reversed_paths"] == offset*len(run["orders"])
    run["verification"] = dict(reader=digest(Path(__file__)), raw=digest(src), checks=totals,
                               largest_block_difference=max(errors))
    save(output, run)
    print(run["verification"], digest(output))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB replay.py OUTPUT_DIR NEW_RECEIPT")
    verify(*map(Path, sys.argv[1:]))
