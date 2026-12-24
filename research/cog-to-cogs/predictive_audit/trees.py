"""Compare the archived allocator to complete-tree and transition-table oracles."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "state-discovery"))
import tiles


def solutions(labels, limit):
    """All partial binary machines, naming states in order of first visit.

    A negative entry denotes a free transition. No evidence reached that
    address. Each such edge can take any of the states independently.
    """
    states = [0]
    colors = [0]
    edges = [-1] * (2 * limit)

    def assign(i):
        if i == len(labels):
            yield tuple(colors), tuple(edges[:2*len(colors)])
            return
        parent, bit = divmod(i - 1, 2)
        address = 2 * states[parent] + bit
        fixed = edges[address]
        if fixed >= 0:
            if labels[i] == colors[fixed]:
                states.append(fixed)
                yield from assign(i + 1)
                states.pop()
            return
        for dest in range(min(len(colors) + 1, limit)):
            new = dest == len(colors)
            if new:
                colors.append(labels[i])
            elif colors[dest] != labels[i]:
                continue
            edges[address] = dest
            states.append(dest)
            yield from assign(i + 1)
            states.pop()
            edges[address] = -1
            if new:
                colors.pop()

    yield from assign(1)


def minimum(labels):
    for size in range(1, len(labels) + 1):
        fits = list(solutions(labels, size))
        if fits:
            assert all(len(colors) == size for colors, _ in fits)
            return size, fits
    raise AssertionError("even the unmerged tree should fit")


def canonical(labels, route):
    """Read the circuit machine in first-visit order, completing leaves by reset."""
    active, edges = [0], []
    for state in active:
        for x in (0, 1):
            addr = 2*state + 1 + x
            dest = route[addr] if addr < len(route) else 0
            if dest not in active:
                active.append(dest)
            edges.append(active.index(dest))
    assert set(active) == {i for i, v in enumerate(route) if i == v}
    return tuple(labels[q] for q in active), tuple(edges)


def disagree(left, right):
    queue = [(0, 0, "")]
    seen = {(0, 0)}
    for i, j, word in queue:
        a, b = left[0][i], right[0][j]
        if a != b:
            return dict(word=word, answers=[a, b])
        for x in (0, 1):
            pair = left[1][2*i+x], right[1][2*j+x]
            if pair not in seen:
                seen.add(pair)
                queue.append((*pair, word + str(x)))
    raise AssertionError("two distinct canonical minima cannot be equivalent")


def alternative(fits, actual):
    for colors, edges in fits:
        row = [max(0, v) for v in edges]
        if (colors, tuple(row)) == actual:
            if -1 not in edges or len(colors) == 1:
                continue
            row[edges.index(-1)] = 1
        return colors, tuple(row)
    raise AssertionError("no alternative")


def binary_oracle(rows, counts):
    hist, ambiguous, completions = Counter(), Counter(), Counter()
    receipt, example = sha256(), None
    for lane in range(1 << 14):
        labels = (0,) + tuple((lane >> i) & 1 for i in range(14))
        size, fits = minimum(labels)
        assert size == sum(((v >> lane) & 1) << i for i, v in enumerate(counts))
        route = [next(j for j, v in enumerate(row) if v & (1 << lane)) for row in rows]
        actual = canonical(labels, route)
        assert sum(colors == actual[0] and all(a < 0 or a == b for a, b in zip(edges, actual[1]))
                   for colors, edges in fits) == 1
        total = sum(size ** edges.count(-1) for _, edges in fits)
        receipt.update(f"{lane} {size} {total}\n".encode())
        hist[size] += 1
        completions[size] += total
        if total > 1:
            ambiguous[size] += 1
            if example is None:
                other = alternative(fits, actual)
                example = dict(outputs_breadth_first=labels, circuit=actual, other=other,
                               first_difference=disagree(actual, other), completions=total)
                assert len(example["first_difference"]["word"]) > 3
    return dict(trees=hist, ambiguous=ambiguous, completions=completions,
                sha256=receipt.hexdigest(), example=example)


def batch(start, width, bits):
    """Consecutive labelings, low bit first. Batch width is a power of two."""
    assert not start % width and width & (width - 1) == 0
    high = (1 << width) - 1
    for b in range(bits):
        stride = 1 << b
        if stride >= width:
            yield high if start & stride else 0
        else:
            # 0...01...1 in alternating blocks, read from the least significant bit.
            yield (high // ((1 << stride) + 1)) << stride


def population(mask):
    return bin(mask).count("1")


def inspect(arity, y, diff, rows, tally, high):
    """Compare the signals to direct suffixes; replay through actual destinations."""
    n = len(y)
    assert len(diff) == len(rows) == n and len(tally) == n.bit_length()
    for i, row in enumerate(rows):
        assert len(diff[i]) == i and len(row) == i + 1
        available = high
        for j in range(i):
            # Enumerate pairs of actual observed labels, without using child signals.
            a, b, width, witness = i, j, 1, 0
            while a < n:
                for k in range(width):
                    witness |= y[a+k] ^ y[b+k]
                width *= arity
                a, b = arity*a+1, arity*b+1
            assert diff[i][j] == witness
            assert row[j] == available & ~witness
            available &= witness
        assert row[i] == available

    # Track the whole tree including repeated visits to the same state.
    level, reached = [{0: high}], [high] + [0]*(n-1)
    for i, active in enumerate(level):
        if arity*i + 1 >= n:
            break
        for x in range(arity):
            nxt = {}
            for q, flag in active.items():
                for dest, pulse in enumerate(rows[arity*q+1+x]):
                    if pulse & flag:
                        nxt[dest] = nxt.get(dest, 0) | (pulse & flag)
            used = output = 0
            for q, flag in nxt.items():
                assert not used & flag
                used |= flag
                reached[q] |= flag
                output |= y[q] & flag
            assert used == high and output == y[arity*i+1+x]
            level.append(nxt)
    assert len(level) == n and reached == [row[-1] for row in rows]

    # Count by partitioning lanes, without a ripple counter.
    groups = [high]
    for flag in reached:
        groups = [(a & ~flag) | (b & flag) for a, b in zip(groups+[0], [0]+groups)]
    for i, plane in enumerate(tally):
        assert plane == sum(mask for k, mask in enumerate(groups) if (k >> i) & 1)
    return Counter({i: population(v) for i, v in enumerate(groups) if v})


def four_port(labels):
    """An independent lower bound from distinct five-tuples and missing colors."""
    signatures = [(labels[i], *labels[4*i+1:4*i+5]) for i in range(5)]
    count = len(set(signatures))
    return count + int(not any(labels[:5]) and any(labels[5:]))


def trees(arity, depth):
    bits = sum(arity**i for i in range(1, depth+1))
    width = 1 << min(bits, 14)
    high = (1 << width) - 1
    hist = [Counter() for _ in range(depth+1)]
    checks = Counter()
    for start in range(0, 1 << bits, width):
        y = [0, *batch(start, width, bits)]
        layers, i = [], 1
        for d in range(1, depth+1):
            layers.append(y[i:i+arity**d])
            i += arity**d
        previous = []
        for d, (signals, diff), rows, count in tiles.stream(arity, iter(layers), depth, high):
            n = len(signals)
            assert signals == y[:n]
            assert all(mask & ~row[-1] == 0 for mask, row in zip(previous, rows))
            previous = [row[-1] for row in rows]
            hist[d] += inspect(arity, signals, diff, rows, count, high)
            checks.update(differences=width*n*(n-1)//2, routes=width*n,
                          tallies=width, answers=width*(n-1))
        if arity == 4:
            expected = [0]*len(count)
            for lane in range(width):
                labels = (0,) + tuple(((start+lane) >> b) & 1 for b in range(bits))
                m = four_port(labels)
                for b in range(len(count)):
                    expected[b] |= ((m >> b) & 1) << lane
            assert expected == count
    result = dict(trees=1 << bits, counts_by_depth=hist, comparisons=checks)
    if arity == 2:
        assert 1 << bits == width
        result["oracle"] = binary_oracle(rows, count)
        assert result["oracle"]["trees"] == hist[-1]
    return result


def literal():
    circuit = tiles.connected()
    checked = 0
    for pins in product((0, 1), repeat=10):
        signals = iter(circuit.literal(pins))
        for n in (3, 7):
            count = sum(next(signals) << i for i in range(n.bit_length()))
            route = []
            for i in range(n):
                row = [next(signals) for _ in range(i+1)]
                assert sum(row) == 1
                route.append(row.index(1))
            assert count == minimum((0,) + pins[:n-1])[0]
        state = 0
        for x in pins[6:]:
            addr = 2*state+1+x
            state = route[addr] if addr < 7 else 0
            assert [next(signals) for _ in range(7)] == [int(i == state) for i in range(7)]
            assert next(signals) == ((0,) + pins)[state]
        assert not list(signals)
        checked += 1
    return checked


if __name__ == "__main__":
    if not __debug__ or not sys.flags.isolated or not sys.flags.no_site:
        raise SystemExit("Run python3 -IBS trees.py")
    print(json.dumps(dict(binary=trees(2, 3), four_port=trees(4, 2), literal=literal()),
                     indent=2, sort_keys=True))
