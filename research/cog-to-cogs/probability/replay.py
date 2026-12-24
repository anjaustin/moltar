"""Arithmetic replay from the tree indexes and raw training/validation rows.

Rebuild credit with all suffixes counted from first occurrence. Check
the sampled words, chosen source, history depth and total probabilities.
"""
from array import array
from collections import Counter, defaultdict
from functools import lru_cache
from math import isclose
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fit import block, codes, digest, load, save, scoring, topic
from record import ABSENT, SEEDS, parts, read
from observe import FREE, FORCED, batches, check, one


class Tree:
    def __init__(self, f):
        self.depth, = struct.unpack("<I", f.read(4))
        c = block(f, 8)
        self.child = {c[i] << 32 | c[i+1]: i//8 for i in range(8, len(c), 8)}
        self.totals = block(f, 1)
        self.edges = block(f, 4)
        block(f, 1)
        self.roots = {k for k in range(1, len(self.totals)) if not c[8*k]}

    def path(self, h, types):
        parent = 0
        for x in reversed(h):
            if isinstance(x, str):  # unknown to the training vocabulary
                break
            parent = self.child.get(parent << 32 | x)
            if parent is None or not types[parent]:
                break
            yield parent
            if types[parent] == 1:
                break

    def index(self):
        # Flat event lists, independent of the native per-address vectors.
        self.types = array("I", [0])*len(self.totals)
        self.end = array("I", [0])*len(self.totals)
        size = 0
        for i, n in enumerate(self.totals):
            self.end[i] = size
            size += n
        self.events = array("I", [0])*size
        self.base = []
        e = self.edges
        for i in range(4, len(e), 4):
            node, y, n = e[i], e[i+1], e[i+2]
            self.types[node] += 1
            self.events[self.end[node]:self.end[node]+n] = array("I", [y])*n
            self.end[node] += n
            if node in self.roots:
                self.base.append(y)
        self.frequency = Counter(self.base)
        self.types[0] = len(self.frequency)

    def offers(self, h):
        yield 0, len(self.base), len(self.frequency)
        for node in self.path(h, self.types):
            yield node, self.totals[node], self.types[node]

    @lru_cache(maxsize=65536)
    def counts(self, node):
        if not node:
            return self.frequency
        return Counter(self.events[self.end[node]-self.totals[node]:self.end[node]])


def checkpoint(run):
    with (run/"model.bin").open("rb") as f:
        words, letters = Tree(f), Tree(f)
        gates = []
        for _ in range(3):
            data = block(f, 3)
            gates.append({k: (a, b) for k, a, b in struct.iter_unpack("<III", data)})
        assert not f.read(1)
    return words, letters, gates


class Sequence:
    def __init__(self):
        self.units = [0]
        self.positions = defaultdict(list)
        self.ends = {}

    def append(self, x):
        # Longest common suffix of every earlier prefix and this one.
        self.ends = {i: self.ends.get(i-1, 0)+1 for i in self.positions[x]}
        self.positions[x].append(len(self.units))
        self.units.append(x)

    def __len__(self):
        return max(self.ends.values(), default=0)+1 if self.positions else 0

    def __getitem__(self, d):
        if not d:
            return self.units[1:]
        return [self.units[i+1] for i, length in self.ends.items() if length >= d]


def route(offers, seq, gates, refs=(), single=False):
    levels = len(refs)
    for d in reversed(range(max(len(offers), levels))):
        private = d < levels and (not single or d == levels-1)
        peer = private and d < len(offers)
        layer = []
        if private:
            if d:
                values = refs[d]
                layer.append((ABSENT, len(values), len(set(values))))
            else:
                layer.append((ABSENT, len(seq.units)-1, len(seq.positions)))
        if d < len(offers):
            layer.append(offers[d])
        for node, n, kinds in layer:
            key = (d.bit_length() + 64*n.bit_length() + 4096*kinds.bit_length()
                   + 262144*(node == ABSENT) + 524288*peer)
            yield (d, node, n, key, *gates.get(key, (0, 0)))


def rebuild(tree, sequences, log, expected, single=False):
    # No split or redistribution here. Count all final suffixes at row
    # close and hide them until their parent has incompatible outcomes.
    totals = array("I", [0])*len(tree.totals)
    types = array("I", [0])*len(tree.totals)
    gates = [{} for _ in expected]
    counts, base = Counter(), set()
    trials = events = 0
    raw = memoryview(log.read_bytes()).cast("I")
    pos = 0
    for row in sequences:
        h = Sequence()
        for y in (*row, 0):
            offers = [(0, totals[0], len(base))] if base else []
            for node in tree.path(h.units, types):
                offers.append((node, totals[node], types[node]))
            for arm, table in enumerate(gates):
                refs = h if arm else ()
                steps = list(route(offers, h, table, refs, single))
                assert raw[pos] == len(steps) and not raw[pos+1], (events, arm, pos)
                pos += 2
                for step in steps:
                    assert tuple(raw[pos:pos+6]) == step, (events, arm, step, tuple(raw[pos:pos+6]))
                    pos += 6
                for d, node, _, key, _, _ in steps:
                    if node == ABSENT:
                        hit = y in refs[d] if d else y in h.positions
                    else:
                        hit = (node << 32 | y) in counts if node else y in base
                    # Two depths may use the same class. Both used the
                    # pre-event votes, and both writes must accumulate.
                    a, b = table.get(key, (0, 0))
                    table[key] = a+hit, b+(not hit)
                    trials += 1
                    if hit:
                        break
            h.append(y)
            events += 1
        for i in range(1, len(h.units)):
            y, node = h.units[i], 0
            for j in range(i-1, -1, -1):
                node = tree.child.get(node << 32 | h.units[j])
                if node is None:
                    break
                k = node << 32 | y
                totals[node] += 1
                if not counts[k]:
                    types[node] += 1
                    if j == i-1:
                        totals[0] += 1
                        base.add(y)
                counts[k] += 1
    assert len(raw) == pos and gates == expected
    totals[0] = 0
    assert totals == tree.totals and len(counts) == len(tree.edges)//4-1
    for node, y, n, _ in struct.iter_unpack("<4I", tree.edges[4:]):
        assert counts[node << 32 | y] == n
    return dict(events=events, address_counts=len(counts), votes=trials, classes=list(map(len, gates)))


def advance(x):
    x = x or 1
    x ^= (x << 13) & 0xffffffff
    x ^= x >> 17
    return (x ^ (x << 5)) & 0xffffffff


class Random:
    def __init__(self, state):
        self.state = state

    def absorb(self, s):
        for c in s:
            self.state = advance(self.state ^ (ord(c)+1))
        self.state = advance(self.state)

    def pick(self, n):
        while True:
            self.state = advance(self.state)
            k = self.state % (1 << n.bit_length())
            if 0 < k <= n:
                return k-1


def draw(rng, tree, steps, refs):
    for d, node, n, _, take, passed in steps:
        if rng.pick(2+take+passed) > take:
            continue
        i = rng.pick(n)
        if node == ABSENT:
            return 1, d, refs[d][i]
        return 0, d, tree.events[tree.end[node]-n+i] if node else tree.base[i]
    return 2, 0, None


def probability(tree, steps, refs, y, tail):
    # Forward sum of products, whereas the native logger folds backwards.
    residual, mass = 1., 0.
    for d, node, n, _, take, passed in steps:
        count = refs[d].count(y) if node == ABSENT else tree.counts(node)[y]
        mass += residual*(take+1)/(2+take+passed)*count/n
        residual *= (passed+1)/(2+take+passed)
    return mass+residual*tail


class Reader:
    def __init__(self, tape, run):
        self.words, self.letters, self.gates = checkpoint(run)
        for t in (self.words, self.letters):
            t.index()
        self.vocab = load(tape/"vocab.json")
        self.ids = {s: i for i, s in enumerate(self.vocab)}

    def symbol(self, h):
        return list(route(list(self.letters.offers(h.units)), h, self.gates[2]))

    def spell(self, rng):
        h = Sequence()
        while True:
            _, _, x = draw(rng, self.letters, self.symbol(h), ())
            if x is None:
                x = rng.pick(0x110000-2048)
                if x >= 33:
                    x += 1
                if x >= 0xd801:
                    x += 2048
            if not x:
                return "".join(chr(u-1) for u in h.units[1:])
            h.append(x)

    @lru_cache(maxsize=None)
    def spelled(self, s):
        if s is None:
            return 0.
        p, h = 1., Sequence()
        for x in (*codes(s), 0):
            p *= probability(self.letters, self.symbol(h), (), x, 1/(0x110000-2048))
            h.append(x)
        return p

    def choose(self, h, rng, arm, truth=()):
        refs = h if arm != "corpus" else ()
        index = 3 if arm.startswith("single") else int(arm != "corpus")
        steps = route(list(self.words.offers(h.units)), h, self.gates[index], refs, index == 3)
        if truth != ():
            steps = list(steps)
        src, d, x = draw(rng, self.words, steps, refs)
        s = self.spell(rng) if src == 2 else x if isinstance(x, str) else self.vocab[x]
        chosen = src, d, s
        if truth == ():
            return chosen
        p = probability(self.words, steps, refs, self.ids.get(truth, truth), self.spelled(truth))
        return chosen, p

    def check_scores(self, rows, out, arm):
        count = 0
        worst = 0.
        with (out/f"{arm}-forced.bin").open("rb") as f:
            for row in rows:
                h, prefix = Sequence(), Random(advance(SEEDS[0]))
                for y in (*parts(row), None):
                    chosen, p = self.choose(h, Random(prefix.state), arm, y)
                    assert chosen == read(f), count
                    q, = struct.unpack("<d", f.read(8))
                    assert isclose(p, q, rel_tol=1e-12) and p > 0, (count, p, q)
                    worst = max(worst, abs(p-q)/q)
                    count += 1
                    if y is not None:
                        prefix.absorb(y)
                        h.append(self.ids.get(y, y))
            assert not f.read(1)
        return dict(events=count, largest_relative_difference=worst)

    def check_free(self, prompts, answers, out, arm, seed):
        total = 0
        for i, (q, forecast, (row, period)) in enumerate(zip(
                prompts, answers, batches(out/f"{arm}-{seed}.bin"), strict=True)):
            h, rng = Sequence(), Random(advance(seed))
            for s in q:
                h.append(self.ids.get(s, s))
                rng.absorb(s)
            for j, recorded in enumerate(row):
                if not j and arm.endswith("handoff") and forecast != ABSENT:
                    predicted = 3, 0, self.vocab[forecast]
                else:
                    predicted = self.choose(h, rng, arm)
                assert predicted == recorded, (arm, seed, i, j, predicted, recorded)
                total += 1
                h.append(self.ids.get(predicted[2], predicted[2]))
            if period:
                assert arm in ("history", "handoff")
                # Independently exhibit the periodic suffix using slices.
                tail = h.units[1:]
                n = len(tail)
                m = next(i+1 for i in range(n-period-1, -2, -1)
                         if i == -1 or tail[i] != tail[i+period])
                low = max(self.words.depth+1, m+period)
                assert n-m-period >= low+32
                assert tail[m:n-period] == tail[m+period:]
                assert all(set(h[d]) == {tail[-period]} for d in range(low, len(h)))
        return total


def training(tape, base):
    run = base/"run"
    one.check(tape, run, base/"one")
    words, letters, gates = checkpoint(run)
    checks = dict(word=rebuild(words, topic.rows(tape/"train.bin"), run/"routes.bin", gates[:2]))
    checks["spelling"] = rebuild(letters, map(codes, load(tape/"vocab.json")[1:]),
                                 run/"spelling.bin", gates[2:])
    del words, letters
    words, _, gates = checkpoint(base/"one")
    checks["single"] = rebuild(words, topic.rows(tape/"train.bin"), base/"one/routes.bin", gates[:2], True)
    return checks


def main(tape, base, out, dataset, receipt):
    data = check(base, out)
    checks = training(tape, base)
    print("Training:", checks, flush=True)
    reader = Reader(tape, base/"run")
    reader.gates.append(checkpoint(base/"one")[2][1])
    rows = scoring.records(dataset, "validation")
    scores = {a: reader.check_scores(rows, out, a) for a in FORCED}
    print("Scoring:", scores, flush=True)
    prompts, answers = [], []
    with (out/"handoff.bin").open("rb") as f:
        for _ in range(data["prompts"]):
            answers.append(struct.unpack("<I", f.read(4))[0])
            q = []
            while n := struct.unpack("<I", f.read(4))[0]:
                q.append("".join(chr(x-1) for x in struct.unpack(f"<{n-1}I", f.read(4*(n-1)))))
            prompts.append(q)
        assert not f.read(1)
    free = {}
    for arm in FREE:
        free[arm] = [reader.check_free(prompts, answers, out, arm, seed) for seed in SEEDS]
        print(arm, free[arm], flush=True)
    save(receipt, dict(reader=digest(Path(__file__)), recordings=digest(out/"recordings.json"),
                       training=checks, forced=scores, decisions=free,
                       responses=len(prompts)*len(FREE)*len(SEEDS)))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 6:
        sys.exit("python -IB replay.py TAPE BASE EVAL DATASET NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
