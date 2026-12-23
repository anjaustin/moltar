"""Privileged comparisons. None of these paths or hidden fields enters the router."""
from collections import Counter, defaultdict
from itertools import combinations, product

from routing import distances


def access(ports, moves, rules):
    """Reachable rules when routing may use any sequence over a subset of ports."""
    assert all(sorted(moves[p]) == list(range(len(rules))) for p in ports)
    results = {}
    for size in range(1, 4):
        for sub in combinations(ports, size):
            seen = set()
            solved, maximum = 0, 0
            for s in range(len(rules)):
                if s in seen:
                    continue
                component = [s]
                seen.add(s)
                for u in component:
                    for p in sub:
                        t = moves[p][u]
                        if t not in seen:
                            component.append(t)
                            seen.add(t)
                count = len({rules[q] for q in component})
                solved += count*len(component)
                maximum = max(count, maximum)
            results["".join(map(str, sub))] = dict(pairs=solved, most_rules=maximum)
    return results


def cycle_cost(ports, moves, rules):
    """Phase zero. Repeated phase blocks permute the grid. Count first hits on orbits."""
    route = [moves[ports[(i & -i).bit_length()-1]] for i in range(1, (1 << (len(ports)-1))+1)]
    seen, solved, total, worst = set(), 0, 0, 0
    for start in range(len(rules)):
        if start in seen:
            continue
        s, sequence, present = start, [], set()
        while s not in seen:
            seen.add(s)
            for move in route:
                sequence.append(rules[s])
                present.add(rules[s])
                s = move[s]
        assert s == start
        solved += len(present)*(len(sequence)//len(route))
        if len(present) != 16 or len(route) < 16:
            continue
        # Nearest visit at or after each phase-zero position, including wraparound.
        nearest = [-1]*16
        n = len(sequence)
        for j in range(2*n-1, -1, -1):
            nearest[sequence[j % n]] = j
            if j < n and j % len(route) == 0:
                assert min(nearest) >= j
                total += sum(nearest)-16*j
                worst = max(worst, max(nearest)-j)
    return solved, total, worst


def blind(ports, moves, rules):
    depths, complete = [], []
    for depth in range(5):
        hits = Counter()
        for cable in product(ports, repeat=depth+1):
            n, total, worst = cycle_cost(cable, moves, rules)
            hits[n] += 1
            if n == len(rules)*16:
                assert depth == 4
                complete.append(dict(wiring=cable, total=total, worst=worst))
        depths.append(dict(depth=depth, tried=sum(hits.values()), best=max(hits),
                           complete=hits[len(rules)*16]))
    assert complete[0]["wiring"] == (1, 0, 0, 0, 2)
    return dict(depths=depths, original=complete[0],
                min_total=min(complete, key=lambda r: (r["total"], r["worst"])),
                min_worst=min(complete, key=lambda r: (r["worst"], r["total"])),
                stop_only_lower_bound=len(rules)*sum(range(16)))


def shortest_path(graph, d, s):
    path = []
    while d[s]:
        port = next(p for p, t in enumerate(graph.move[s]) if d[t] == d[s]-1)
        path.append((s, graph.output[s], port))
        s = graph.move[s][port]
    return path + [(s, graph.output[s], None)]


def geometry(graph):
    count = [bin(i).count("1") for i in range(16)]
    restrictions = dict(strict=lambda e, f: count[f] < count[e],
                        nonincrease=lambda e, f: count[f] <= count[e],
                        preserve=lambda e, f: not f & ~e)
    unrestricted = distances(graph)
    hist = Counter(d for row in unrestricted for d in row)
    assert min(hist) == 0
    report = dict(unrestricted=dict(histogram=hist, total=sum(d*n for d, n in hist.items())))
    for key, allowed in restrictions.items():
        ds = distances(graph, allowed)
        costs = [d for row in ds for d in row if d >= 0]
        report[key] = dict(reachable=len(costs), worst=max(costs))
        if key == "nonincrease":
            examples = [(unrestricted[g][s], g, s) for g, row in enumerate(ds)
                        for s, d in enumerate(row) if d < 0]
            if examples:
                _, g, s = min(examples)
                report["barrier"] = dict(goal=g, path=shortest_path(graph, unrestricted[g], s),
                                         next_outputs=[graph.output[t] for t in graph.move[s]])
    groups = defaultdict(list)
    for goal, row in enumerate(unrestricted):
        for s, d in enumerate(row):
            if d:
                choices = {p for p, t in enumerate(graph.move[s]) if row[t] == d-1}
                groups[graph.output[s], goal].append((s, choices))
    split = {k: data for k, data in groups.items() if not set.intersection(*(v for _, v in data))}
    report["first_action"] = dict(groups=len(groups), incompatible=len(split),
                                  affected=sum(map(len, split.values())))
    for (y, goal), data in sorted(split.items()):
        witness = next(((a, b) for a, b in combinations(data, 2) if not a[1] & b[1]), None)
        if witness:
            report["first_action"]["witness"] = dict(
                current=y, goal=goal, fields=[dict(field=s, shortest_ports=sorted(opts),
                                                  next_outputs=[graph.output[t] for t in graph.move[s]])
                                              for s, opts in witness])
            break
    return report
