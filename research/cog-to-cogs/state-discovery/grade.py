"""Read state allocation and grade without feeding any findings to the fabric."""
from collections import Counter
from itertools import combinations


def decode(rows, tally, lanes):
    high = (1 << lanes)-1
    routes = [[] for _ in range(lanes)]
    for i, row in enumerate(rows):
        occupied = 0
        for j, mask in enumerate(row):
            assert not occupied & mask
            occupied |= mask
            while mask:
                bit = mask & -mask
                routes[bit.bit_length()-1].append(j)
                mask -= bit
        assert occupied == high and len(row) == i+1
    for lane, route in enumerate(routes):
        count = sum(((v >> lane) & 1) << b for b, v in enumerate(tally))
        assert len(route) == len(rows)
        assert count == sum(i == s for i, s in enumerate(route))
    return routes


def follow(route, y, arity, depth):
    """Reduction of the one-hot reader: exactly one row receives a pulse."""
    states, start, leaves = [0], 0, len(route)
    for _ in range(depth):
        end = len(states)
        for q in states[start:]:
            child = q*arity+1
            if child < leaves:
                states.extend(route[child:child+arity])
            else:
                states.extend([0]*arity)
        start = end
    return bytes(y[i] for i in states)


def product_check(key, arity, route, y):
    """Exhaust all reachable pairs, even after finding a shortest failure."""
    queue = [(0, 0, "")]
    visited, used = {(0, 0)}, {0}
    first = None
    for s, i, w in queue:
        if first is None and key[(arity+1)*s] != y[i]:
            first = w
        for x in range(arity):
            t = key[(arity+1)*s+1+x]
            addr = arity*i+1+x
            j = route[addr] if addr < len(route) else 0
            if (t, j) not in visited:
                queue.append((t, j, w+str(x)))
                visited.add((t, j))
                used.add(j)
    return first, used


def separation(y, arity, i, j):
    """Find a depth with differing answers to aligned suffixes, directly."""
    assert i < j
    width = 1
    depth = 0
    while j < len(y):
        if y[i:i+width] != y[j:j+width]:
            return depth
        width *= arity
        i, j = arity*i+1, arity*j+1
        depth += 1
    return None


def measure(key, labels, route, arity, depth, prior, clean, holdout, received=None):
    truth = labels[:len(route)]
    y = truth if received is None else received
    selected = tuple(i for i, t in enumerate(route) if i == t)
    needed = len(key)//(arity+1)
    first, used = product_check(key, arity, route, y)
    predicted = follow(route, y, arity, depth+int(holdout))
    correct = predicted[:len(y)] == truth
    exact = first is None
    size_ok = len(selected) == needed
    a = Counter(runs=1, exact=int(exact), correct_size=int(size_ok),
                correct_size_wrong_rule=int(size_ok and not exact),
                fits_evidence=int(correct), observed_answers=len(y)-1,
                observed_errors=0 if correct else sum(i != j for i, j in zip(predicted, truth)),
                selected=len(selected), unsupported_routes=len(used.difference(selected)))
    if holdout:
        a["heldout"] = arity**(depth+1)
        a["heldout_errors"] = sum(i != j for i, j in zip(predicted[len(y):], labels[len(y):]))
    if clean:
        assert correct and set(prior).issubset(selected) and set(selected) == used
        assert all(route[q] == q for q in route)
        assert len(selected) <= needed
        for i, j in combinations(selected, 2):
            length = separation(y, arity, i, j)
            assert length is not None, (i, j, depth, key)
            a["witnesses"] += 1
            a["delayed_witnesses"] += length > 0
        if first is not None:
            assert len(first) > depth
    detail = dict(count=len(selected), reachable=len(used), first_error=first,
                  errors_on_evidence=a["observed_errors"], slots=selected)
    return a, selected, detail
