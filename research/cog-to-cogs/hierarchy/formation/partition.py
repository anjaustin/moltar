"""Finite four-bit partitions of the original WikiText first-hit observations."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import HERE, ITEM, check, digest, save, sources

FIELDS = ("mass", "row_size", "row_overlap", "sentence_size", "sentence_overlap",
          "fragment_size", "fragment_overlap", "successors")
ORDERS = {"broad": (1, 2, 3, 4), "local": (4, 3, 2, 1), "joint": (0,)*4, "pooled": ()}
METRICS = ("first_hit", "now", "literal")


def best_split(groups, horizon):
    # Maximize the sum of squared class counts divided by child size.
    # The parent term is constant. A zero horizon uses all five outcomes.
    size = 2 if horizon else 5
    totals = [0]*size
    hist = [{} for _ in FIELDS]
    for x, counts in groups:
        if horizon:
            counts = (sum(counts[:horizon]), sum(counts[horizon:]))
        for k, n in enumerate(counts):
            totals[k] += n
        for j, value in enumerate(x):
            group = hist[j].setdefault(value, [0]*size)
            for k, n in enumerate(counts):
                group[k] += n
    best = None
    for field, bins in enumerate(hist):
        left, right = [0]*size, totals.copy()
        for cut in sorted(bins)[:-1]:
            for k, n in enumerate(bins[cut]):
                left[k] += n
                right[k] -= n
            a, b = sum(left), sum(right)
            score = Fraction(sum(n*n for n in left), a)+Fraction(sum(n*n for n in right), b)
            proposal = score, min(a, b), -field, -cut
            if best is None or proposal > best:
                best = proposal
    if best is not None:
        return -best[2], -best[3]


def learn(groups, order):
    # A heap index encodes the prefix of binary decisions. Once chosen,
    # a split stays fixed while its children acquire their own questions.
    tree = {}

    def grow(node, depth, rows):
        if len(rows) < 2 or depth == len(order):
            return
        field, cut = best_split(rows, order[depth])
        tree[node] = field, cut
        children = ([], [])
        for pair in rows:
            children[pair[0][field] > cut].append(pair)
        for bit, child in enumerate(children):
            assert child
            grow(2*node+bit, depth+1, child)

    grow(1, 0, list(groups.items()))
    return tree


def leaf(tree, x):
    node = 1
    while node in tree:
        field, cut = tree[node]
        node = 2*node+(x[field] > cut)
    return node


def freeze(tree, history):
    counts = defaultdict(lambda: ([0]*5, Counter()))
    for x, y, band in history:
        events, words = counts[leaf(tree, x)]
        events[band] += 1
        words[y] += 1
    readout, record = {}, {}
    for node, (events, words) in counts.items():
        assert sum(events) == sum(words.values())
        readout[node] = events, words, sum(events), len(words)
        record[node] = events, sorted(words.items())
    sha = sha256(json.dumps([tree, record], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return readout, dict(nodes=tree, groups=len(tree)+1, readout=sha)


def probabilities(stats, y, band, base_n, base_d):
    a, words, n, d = stats
    # Normalize the same five exclusive outcomes regardless of stage order.
    first = (4*a[band]+(4 if band == 4 else 1), 4*n+8)
    now = (a[4]+1 if band == 4 else n-a[4]+1, n+2)
    literal = ((words[y]*base_d+d*base_n, (n+d)*base_d) if n else (base_n, base_d))
    return first, now, literal


def by_row(path, n):
    with path.open("rb") as f:
        item = f.read(ITEM.size)
        for i in range(1, n+1):
            row = []
            while item:
                values = ITEM.unpack(item)
                if values[0] != i:
                    assert values[0] > i
                    break
                row.append((values[1:9], *values[9:]))
                item = f.read(ITEM.size)
            yield row
        assert not item


def score(dest):
    info = check(dest)
    rows = by_row(dest/"cases.bin", info["rows"])
    history, words, groups = [], Counter(), defaultdict(lambda: [0]*5)
    blocks, cases = [], 0
    totals = {name: {m: [] for m in METRICS} for name in ORDERS}
    paired = {name: {m: Counter() for m in METRICS} for name in ORDERS if name != "broad"}
    start = 0
    empty = ([0]*5, Counter(), 0, 0)
    while start < info["rows"]:
        end = min(info["rows"], max(1, 2*start))
        trees, lookup, description = {}, {}, {}
        for name, order in ORDERS.items():
            trees[name] = learn(groups, order)
            lookup[name], description[name] = freeze(trees[name], history)
        assert cases == len(history) == sum(words.values())
        # All partitions and tables for this block are fixed before reading
        # its first case. Only vocabulary size follows the original row clock.
        block = dict(after=start, through=end, earlier_cases=cases, partition=description)
        loss = {name: {m: [] for m in METRICS} for name in ORDERS}
        new = []
        for _ in range(start, end):
            row = next(rows)
            if not row:
                continue
            products = {name: [[1, 1] for _ in METRICS] for name in ORDERS}
            for x, y, band, vocab in row:
                assert 0 < y <= vocab
                for name in ORDERS:
                    stats = lookup[name].get(leaf(trees[name], x), empty)
                    probs = probabilities(stats, y, band, words[y]+1, cases+vocab)
                    for metric, pair, (a, b) in zip(METRICS, products[name], probs, strict=True):
                        assert 0 < a <= b
                        loss[name][metric].append(-log2(a/b))
                        pair[0] *= a
                        pair[1] *= b
                new.append((x, y, band))
            for name in paired:
                for m, (a, b), (c, d) in zip(METRICS, products["broad"], products[name], strict=True):
                    delta = a*d-c*b
                    paired[name][m]["better" if delta > 0 else "worse" if delta < 0 else "tied"] += 1
        block["bits"] = {name: {m: fsum(v) for m, v in scores.items()} for name, scores in loss.items()}
        block["scored"] = len(new)
        blocks.append(block)
        for name in ORDERS:
            for m in METRICS:
                totals[name][m].append(block["bits"][name][m])
        for x, y, band in new:
            words[y] += 1
            groups[x][band] += 1
        history.extend(new)
        cases += len(new)
        start = end
    assert next(rows, None) is None and cases == sum(info["bands"].values())
    for name, metrics in paired.items():
        for m, counters in metrics.items():
            counters["bits_saved"] = fsum(a-b for a, b in zip(totals[name][m], totals["broad"][m], strict=True))
    bits = {name: {m: fsum(v) for m, v in group.items()} for name, group in totals.items()}
    return dict(inputs=info, reader=digest(Path(__file__)), fields=FIELDS, orders=ORDERS, cases=cases,
                blocks=blocks, bits=bits, broad_vs=paired)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        sys.exit("python -IB partition.py OUTPUT_DIR")
    folder = Path(sys.argv[1])
    result = score(folder)
    save(folder/"partition.json", result)
    print(result["bits"], result["broad_vs"], digest(folder/"partition.json"))
