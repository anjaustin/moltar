"""Feedback-free product traversal and matched interventions on unseen words."""
from collections import Counter
from itertools import combinations, product

from predict import PORTS, WORDS, step

SYMBOLS = tuple((x,) for x in PORTS)
FIVE = tuple(product(PORTS, repeat=5))
SIX = tuple(product(PORTS, repeat=6))
PAIRS = tuple(((x, a)+tail, (x, b)+tail)
              for x, (a, b), tail in product(PORTS, combinations(PORTS, 2),
                                              product(PORTS, repeat=4)))
POPCOUNT = tuple(bin(i).count("1") for i in range(16))
ALL = 15


def difference(key, table, mask=3):
    """All reachable pairs, including the empty word, or a shortest witness."""
    queue, visited = [(0, 0, ())], {(0, 0)}
    for i, s, w in queue:
        if key[i] != (s & 1):
            return w
        for x in PORTS:
            j, v = 5*key[i+1+x], step(table, s, x) & mask
            if (j, v) not in visited:
                visited.add((j, v))
                queue.append((j, v, w+(x,)))
    return None


def suffix_difference(key, lessons):
    queue, seen = [(0, (), ())], {(0, ())}
    for i, suffix, w in queue:
        if key[i] != lessons[suffix]:
            return w
        for x in PORTS:
            j, s = 5*key[i+1+x], (suffix+(x,))[-4:]
            if (j, s) not in seen:
                seen.add((j, s))
                queue.append((j, s, w+(x,)))
    return None


def future(table, state):
    """Bit x is the next output if the common action is x."""
    return sum((step(table, state, x) & 1) << x for x in PORTS)


def complete(a, b, now, want_a, want_b, next_a, next_b):
    if (a & 1) != now or (b & 1) != now:
        return 0
    return ALL ^ ((next_a ^ want_a) | (next_b ^ want_b))


def match(key, lessons, tables, score, swaps):
    """Bucket only after executing all actual histories. Count each input pair once."""
    truth, trace = {(): 0}, {(): 0}
    observed = {(): (0,)*len(tables)}
    for words in (WORDS, FIVE, SIX):
        for w in words:
            stem, x = w[:-1], w[-1]
            i = truth[w] = 5*key[truth[stem]+x+1]
            trace[w] = (trace[stem] << 1) | key[i]
            observed[w] = tuple(step(t, s, x) & m
                                for s, (t, m) in zip(observed[stem], tables))
    for w in FIVE:
        target = key[truth[w]]
        for j, s in enumerate(observed[w]):
            score[j]["five"] += (s & 1) == target
        score[-1]["five"] += lessons[w[-4:]] == target

    # Both branches share their final four symbols. The window model gets
    # its own current and next predictions from these actual suffixes.
    suffixes = {w: (lessons[w], sum(lessons[w[1:]+(x,)] << x for x in PORTS))
                for w in product(PORTS, repeat=4)}
    counts = Counter((truth[a], truth[b], observed[a], observed[b], suffixes[a[-4:]])
                     for a, b in PAIRS if trace[a] == trace[b])
    next_true = {i: sum(key[5*key[i+1+x]] << x for x in PORTS)
                 for i in range(0, len(key), 5)}
    next_out = [tuple(future(t, s) for s in range(4)) for t, m in tables]
    totals = Counter()
    for (i, j, sa, sb, (recent, after)), n in counts.items():
        now = key[i]
        assert now == key[j]
        u, v = next_true[i], next_true[j]
        diverge, agree = u ^ v, ALL ^ (u ^ v)
        totals["matched_histories"] += n
        totals["diverge"] += n*POPCOUNT[diverge]
        totals["agree"] += n*POPCOUNT[agree]
        passes = [complete(a, b, now, u, v, f[a], f[b])
                  for a, b, f in zip(sa, sb, next_out)]
        passes.append(complete(recent, recent, now, u, v, after, after))
        for result, bits in zip(score, passes):
            result["diverge"] += n*POPCOUNT[bits & diverge]
            result["agree"] += n*POPCOUNT[bits & agree]

        # Only the high bit of each learned state comes from the opposite run.
        a, b = sa[0], sb[0]
        a1, b1 = (a & 1) | (b & 2), (b & 1) | (a & 2)
        if a != a1:
            f = next_out[0]
            transferred = complete(a1, b1, now, v, u, f[a1], f[b1])
            changed = (f[a] ^ f[a1]) | (f[b] ^ f[b1])
            swaps["different_bits_diverge"] += n*POPCOUNT[diverge]
            swaps["both_transferred"] += n*POPCOUNT[diverge & passes[0] & transferred]
            swaps["different_bits_agree"] += n*POPCOUNT[agree]
            swaps["changed_on_agreement"] += n*POPCOUNT[agree & changed]
            swaps["lost_correct_on_agreement"] += n*POPCOUNT[agree & passes[0] & changed]
    return totals


def primary_scores(panel, labels, fits, original, latest):
    names = ("learned", "original", "clamped", "substitute_lessons", "last_four")
    scores = [Counter() for _ in names]
    failures, totals, swaps = {}, Counter(), Counter()
    totals["behaviors"] = len(panel)
    totals["length_five"] = len(panel)*len(FIVE)
    totals["candidate_history_pairs"] = len(panel)*len(PAIRS)
    substituted = fits[latest] & 0xffffffff
    for key in panel:
        learned = fits[key] & 0xffffffff
        tables = ((learned, 3), (original[key], 1), (learned, 1), (substituted, 3))
        lessons = dict(zip(WORDS, labels[key]))
        lessons[()] = 0
        failed = [difference(key, t, m) for t, m in tables]
        failed.append(suffix_difference(key, lessons))
        for name, score, witness in zip(names, scores, failed):
            score["all_finite"] += witness is None
            if witness is not None:
                failures.setdefault(name, dict(key=key.hex(), word=witness))
        counts = match(key, lessons, tables, scores, swaps)
        totals.update(counts)
        totals["behaviors_with_divergence"] += counts["diverge"] > 0
        totals["behaviors_with_agreement"] += counts["agree"] > 0
    assert totals["diverge"] + totals["agree"] == 4*totals["matched_histories"]
    return dict(totals=dict(totals), correct=dict(zip(names, scores)),
                first_failure=failures, swap=dict(swaps))
