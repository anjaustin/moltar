"""Reconstruct set scores and credit independently, then replay every draw."""
from collections import Counter
from math import isclose
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import (ARMS, GEN, SEEDS, digest, load, parent, recording_inputs, save,
                 scoring, tape, verify)
from fit import topic
from observe import batches
from record import ABSENT, parts, read
from replay import Random, Reader, Sequence, advance, draw, probability, route


class Index:
    def __init__(self, n):
        self.rows = []
        self.postings = [0]*n
        self.visits = [0]*n
        self.frequency = [0]*n
        self.succ = [set() for _ in range(n)]
        self.nonempty = 0
        self.tables = [{}, {}]

    def store(self, types):
        bit = 1 << len(self.rows)
        for y in types:
            self.postings[y] |= bit
            self.visits[y] += 1
        self.rows.append(types)
        self.nonempty += bool(types)

    def close(self, row):
        self.store(list(dict.fromkeys(row)))
        for x, y in zip([0]+row, row):
            if y not in self.succ[x]:
                self.frequency[y] += 1
                self.succ[x].add(y)

    def weight(self, u):
        if not isinstance(u, int) or not self.visits[u]:
            return 0
        return self.nonempty.bit_length()-self.visits[u].bit_length()

    def restore(self, path, compare=False):
        with path.open("rb") as f:
            def word():
                return struct.unpack("<I", f.read(4))[0]

            def size():
                return struct.unpack("<Q", f.read(8))[0]

            nr = word()
            if compare:
                assert nr == len(self.rows)
            for i in range(nr):
                n = size()
                row = list(struct.unpack(f"<{n}I", f.read(4*n)))
                assert len(set(row)) == n
                if compare:
                    assert row == self.rows[i]
                else:
                    self.store(row)
            count = size()
            for x, y in struct.iter_unpack("<II", f.read(count*8)):
                if compare:
                    assert y in self.succ[x]
                else:
                    self.succ[x].add(y)
                    self.frequency[y] += 1
            assert count == sum(map(len, self.succ)) == sum(self.frequency)
            for i in range(2):
                table = {k: (a, b) for k, a, b in struct.iter_unpack("<III", f.read(word()*12))}
                if compare:
                    assert table == self.tables[i]
                else:
                    self.tables[i] = table
            assert not f.read(1)
        self.common = {u for u in range(len(self.visits)) if self.weight(u) == 0}
        self.remaining = [count-sum(self.frequency[u] for u in s) for s in self.succ]


class Cache:
    def __init__(self, db):
        self.db = db
        self.seen = set()
        self.planes = []
        self.winner, self.peak, self.x = ABSENT, 0, 0

    def append(self, u, update=True):
        self.x = u
        if u in self.seen:
            return
        self.seen.add(u)
        gain = self.db.weight(u)
        if not gain or not update:
            return
        # Independent global bitsets. Add each set bit separately; find the
        # maximum again across *all* rows, including those left unchanged.
        for j in range(gain.bit_length()):
            if not (gain >> j) & 1:
                continue
            mask = self.db.postings[u]
            while mask:
                while len(self.planes) <= j:
                    self.planes.append(0)
                self.planes[j], mask = self.planes[j] ^ mask, self.planes[j] & mask
                j += 1
        candidates, peak = -1, 0
        for plane in reversed(self.planes):
            a = candidates & plane
            peak = 2*peak + bool(a)
            if a:
                candidates = a
        self.winner = (candidates & -candidates).bit_length()-1
        self.peak = peak

    def novel(self, y):
        return (isinstance(self.x, int) and self.db.visits[self.x] and isinstance(y, int) and
                self.db.visits[y] and y not in self.seen and y not in self.db.succ[self.x])

    def available(self):
        return self.db.remaining[self.x] - sum(self.db.frequency[u] for u in self.seen
                                               if isinstance(u, int) and u not in self.db.succ[self.x])

    def offer(self, logged, training=False):
        db = self.db
        members = []
        if self.peak and isinstance(self.x, int) and db.visits[self.x]:
            unavailable = db.succ[self.x]
            members = [u for u in db.rows[self.winner] if u not in self.seen and u not in unavailable
                       and (db.weight(u) if training else u not in db.common)]
        mass = sum(db.frequency[u] for u in members)
        keys, votes = [0, 0], [(0, 0), (0, 0)]
        if mass:
            for i, feature in enumerate((self.peak, len(db.succ[self.x]))):
                keys[i] = mass.bit_length()+64*len(self.seen).bit_length()+4096*feature.bit_length()
                votes[i] = db.tables[i].get(keys[i], (0, 0))
        actual = (self.peak, self.winner, len(members), mass, *keys, *votes[0], *votes[1])
        assert actual == logged, (actual, logged)
        return members


def training(b, run):
    seal = verify(b, run)
    db = Index(len(load(tape(b)/"vocab.json")))
    records = struct.iter_unpack("<10I", (run/"commits.bin").read_bytes())
    totals = Counter()
    for row in topic.rows(tape(b)/"train.bin"):
        cache, deferred = Cache(db), []
        whole = set(row)
        for y in [*row, 0]:
            log = next(records)
            members = cache.offer(log, True)
            totals["events"] += 1
            if cache.novel(y):
                totals["novel"] += 1
                if members:
                    totals["offered"] += 1
                    # These members are absent from the prefix. Their
                    # occurrence anywhere in the row must be in the suffix.
                    eventual = not whole.isdisjoint(members)
                    immediate = y in members
                    totals["future"] += eventual
                    totals["now"] += immediate
                    deferred.append((0, log[4], eventual))
                    if eventual:
                        deferred.append((1, log[5], immediate))
            if y:
                cache.append(y)
        for i, k, hit in deferred:
            wins, losses = db.tables[i].get(k, (0, 0))
            db.tables[i][k] = wins+hit, losses+(not hit)
        db.close(row)
    assert next(records, None) is None
    db.restore(run/"sets.bin", compare=True)
    totals.update(rows=len(db.rows), nonempty=db.nonempty, tickets=sum(db.frequency),
                  future_classes=len(db.tables[0]), now_classes=len(db.tables[1]))
    assert dict(totals) == {k: v for k, v in seal["stats"].items() if k != "train_ns"}
    return totals


def prob(a, b):
    return (a+1)/(a+b+2)


def use(cache, log, y):
    return (sum(log[6:8]) and sum(log[8:10]) and cache.novel(y) and cache.available() != log[3])


def redraw(reader, cache, log, members, rng, y):
    inside = (rng.pick(2+sum(log[6:8])) <= log[6] and rng.pick(2+sum(log[8:10])) <= log[8])
    if inside == (y in members):
        return y
    if inside:
        target = rng.pick(log[3])
        for w in members:
            target -= reader.words.frequency[w]
            if target < 0:
                return w
        raise AssertionError("set draw")
    while True:
        w = reader.words.base[rng.pick(len(reader.words.base))]
        if cache.novel(w) and w not in members:
            return w


def replay(reader, db, ev, rows, arm, seed, forced):
    name = f"{arm}-forced" if forced else f"{arm}-{seed}"
    log = struct.iter_unpack("<11I", (ev/f"{name}.trace").read_bytes())
    count = changed = 0
    worst = 0.
    with (ev/f"{name}.bin").open("rb") as f:
        for prompt, target, first in rows:
            h, cache, extra = Sequence(), Cache(db), {}
            rng = Random(advance(seed))

            def append(w, update):
                x = reader.ids.get(w, w)
                if isinstance(x, str):
                    extra.setdefault(x, len(reader.vocab)+len(extra))
                h.append(x)
                cache.append(x, update)

            if not forced:
                for w in prompt:
                    rng.absorb(w)
                    append(w, True)
            j = 0
            while True:
                count += 1
                entry = next(log)
                p = entry[:10]
                members = cache.offer(p)
                random = Random(rng.state) if forced else rng
                if j == 0 and not forced and first != ABSENT and arm.endswith("-handoff"):
                    src, d, y = 3, 0, first
                else:
                    steps = list(route(list(reader.words.offers(h.units)), h, reader.gates[1], h, True))
                    src, d, y = draw(random, reader.words, steps, h)
                assert entry[-1] == (ABSENT if y is None else extra.get(y, y))
                if src == d == 0 and use(cache, p, y):
                    z = redraw(reader, cache, p, members, random, y)
                    changed += z != y
                    y = z
                text = reader.spell(random) if src == 2 else y if isinstance(y, str) else reader.vocab[y]
                assert (src, d, text) == read(f), (name, count)
                if forced:
                    text = target[j]
                    u = reader.ids.get(text, text)
                    expected = probability(reader.words, steps, h, u, reader.spelled(text))
                    if use(cache, p, u):
                        # Compute the increment to the old unconditional mass.
                        reach = 1.
                        for _, _, _, _, a, b in steps[:-1]:
                            reach *= (b+1)/(a+b+2)
                        share = prob(*p[6:8])*prob(*p[8:10])
                        total = cache.available()
                        old = p[3]/total
                        scale = share/old if u in members else (1-share)/(1-old)
                        base = reach*prob(*steps[-1][-2:])*reader.words.frequency[u]/len(reader.words.base)
                        expected += base*(scale-1)
                    actual, = struct.unpack("<d", f.read(8))
                    worst = max(worst, abs(expected/actual-1))
                    assert isclose(actual, expected, rel_tol=1e-11), (actual, expected)
                    if text is not None:
                        rng.absorb(text)
                if text is None:
                    break
                append(text, arm.startswith("growing") or (forced and j < len(prompt)))
                j += 1
        assert not f.read(1) and next(log, None) is None
    return dict(decisions=count, changed_tickets=changed, largest_relative_error=worst)


def sequences(b):
    forced, free = [], []
    with (parent(b)/"confirmed/handoff.bin").open("rb") as f:
        for raw in scoring.records(b/"wikitext2/dataset", "validation"):
            spans = list(re.finditer(rb"\S+", raw))
            text = parts(raw)
            prompt = text
            if len(spans) > 8:
                prompt = parts(raw[:spans[7].end()])
                first, = struct.unpack("<I", f.read(4))
                for unit in prompt:
                    n, = struct.unpack("<I", f.read(4))
                    assert n == len(unit)+1
                    assert list(struct.unpack(f"<{n-1}I", f.read(4*(n-1)))) == [ord(c)+1 for c in unit]
                assert f.read(4) == bytes(4)
                free.append((prompt, None, first))
            forced.append((prompt, [*text, None], ABSENT))
        assert not f.read(1)
    return forced, free


def recordings(b, run):
    ev = run/"eval"
    rec = load(ev/"recordings.json")
    assert rec["inputs"] == recording_inputs(b, run)
    assert all(digest(ev/name) == sha for name, sha in rec["files"].items())
    return digest(ev/"recordings.json")


def inference(b, run):
    seal = recordings(b, run)
    reader = Reader(tape(b), parent(b)/"one")
    db = Index(len(reader.vocab))
    db.restore(run/"sets.bin")
    assert all(reader.words.frequency[y] == n for y, n in enumerate(db.frequency) if y)
    forced, free = sequences(b)
    result = {}
    for arm in ARMS:
        result[arm] = replay(reader, db, run/"eval", forced, arm, SEEDS[0], True)
        for label in (arm, arm+"-handoff"):
            for seed in SEEDS:
                result[f"{label}-{seed}"] = replay(reader, db, run/"eval", free, label, seed, False)
        print(arm, "replayed", flush=True)
    return dict(recordings=seal, checks=result)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4 or sys.argv[1] not in ("training", "inference"):
        sys.exit("python -IB verify.py training|inference BUILD_ROOT RUN")
    mode = sys.argv[1]
    b, run = map(Path, sys.argv[2:])
    data = (training if mode == "training" else inference)(b, run)
    save(run/f"{mode}.json", dict(reader=digest(Path(__file__)), model=digest(run/"sealed.json"), **data))
    print(mode, data)
