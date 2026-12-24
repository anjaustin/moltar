"""Check all branches with plain arithmetic and recount the queried pairs from training.

    python -IB replay.py TAPE DOCUMENT_RUN_ROOT RECORDINGS NEW_RECEIPT
"""
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from records import (ABSENT, DOC, PAIRS, Step, boundaries, digest, module, recordings,
                     save, traces, verify)

reference = module("replay")


def recent(seq):
    # Reconstruct by looking backwards, independently of the native list updates.
    return tuple(islice(dict.fromkeys(x for x in reversed(seq) if x not in (0, ABSENT)), 16))


def context(mode, history, start, j):
    if not j:
        return () if mode in ("local", "late") else recent(history[:-1])
    if mode in ("local", "split"):
        return ()
    if mode == "snapshot":
        return recent(history[:start])
    if mode == "echo":
        return recent(history[start:-1])
    assert mode in ("mixed", "late")
    return recent(history[:-1])


def cases(boundary, responses, branches):
    for mode, batch in responses.items():
        for i, r in enumerate(batch):
            yield mode, i, boundary[i][1], r
    for (i, j, pulse), r in branches.items():
        prefix = responses["mixed"][i].units[:j]
        yield "late" if pulse else "local", i, boundary[i][1]+[(x, x) for x in prefix], r


def recount(tape, trials):
    # Limit the *index* to pairs probed on these trajectories. Examine every
    # training event. No observed outcome is taken from a validation target.
    needed = defaultdict(set)
    for mode, _, initial, response in trials:
        h = [x for x, _ in initial]
        start = len(h)
        for j in range(len(response.units)+1):
            needed[h[-1]].update(context(mode, h, start, j))
            if j < len(response.units):
                h.append(response.units[j])
    counts = defaultdict(Counter)
    earlier = {}
    x = 0
    for y in memoryview((tape/"train.bin").read_bytes()).cast("I"):
        if x in needed:
            for u in earlier:
                if u in needed[x]:
                    counts[u, x][y] += 1
        if not y:
            earlier.clear()
        elif x:
            earlier.pop(x, None)
            earlier[x] = None
            if len(earlier) > 16:
                del earlier[next(iter(earlier))]
        x = y
    # Insertion order breaks ties at the earliest observation.
    return {k: (c.total(), max(c, key=c.get), c) for k, c in counts.items()}


class Reader:
    def __init__(self, folder, counts):
        self.state = reference.state(folder)
        with (folder/"pooled.bin").open("rb") as f:
            self.pooled = reference.block(f, 4)
        # Read only the learned class votes from document.bin. All cue
        # frequencies, pair winners and support have a separate source.
        with (folder/"document.bin").open("rb") as f:
            f.seek(-8192*16-8, 2)
            self.votes = reference.block(f, 4)
            assert len(self.votes) == 8192*4 and not f.read(1)
        cells, edges = self.state["cells"], self.state["edges"]
        self.child = {cells[j] << 32 | cells[j+1]: j//8 for j in range(8, len(cells), 8)}
        self.support = {edges[j] << 32 | edges[j+1]: edges[j+2] for j in range(4, len(edges), 4)}
        self.counts = counts
        self.cache = {}

    def select(self, node, prior):
        s = self.state
        values = (prior, s["cells"][8*node+2], s["recent"][node], s["err"][4*node])
        avail = sum(1 << j for j, x in enumerate(values) if x != ABSENT)
        root = not s["cells"][8*node]
        support = self.support.get(node << 32 | prior, 0)
        cls = root | (s["totals"][node].bit_length() << 1) | (support.bit_length() << 7)
        choice = reference.leader(s["policy"][4*node:4*node+4], avail)
        if choice is None:
            choice = reference.leader(self.pooled[4*cls:4*cls+4], avail)
        return values[int(root) if choice is None else choice]

    def read(self, h, cues):
        node, local = 0, ABSENT
        for x in reversed(h):
            node = self.child.get(node << 32 | x)
            if node is None:
                break
            key = node, local
            if key not in self.cache:
                self.cache[key] = self.select(node, local)
            local = self.cache[key]
            if not self.state["cells"][8*node+6]:
                break
        wins, answer = [], local
        if local != ABSENT:
            for k, cue in enumerate(cues):
                pair = self.counts.get((cue, h[-1]))
                if pair is None or pair[1] == answer:
                    continue
                total, best, c = pair
                support = c[answer]
                cls = int(k == 0) | (total.bit_length() << 1) | (support.bit_length() << 7)
                left, right = self.votes[4*cls:4*cls+2]
                if right >= left+2:
                    wins.append((k, cue, answer, best, total, support, c[best], cls, left, right))
                    answer = best
        return Step(local, answer, tuple(wins))

    def check(self, mode, i, initial, response, trace):
        h = [x for x, _ in initial]
        start = len(h)
        seen, pairs = {}, initial.copy()
        for j in range(len(response.units)+1):
            cues = context(mode, h, start, j)
            key = tuple(pairs[-self.state["depth"]:]), cues, j == 0
            if key in seen:
                assert response.status == "cycle" and j == len(response.units)
                assert seen[key] == response.entry, (mode, i, j)
                return j
            seen[key] = j
            d = self.read(h, cues)
            if mode == "mixed":
                assert d == trace[j], (i, j, d, trace[j])
            if j == len(response.units):
                assert d.answer in (0, ABSENT) and response.status == ("end" if not d.answer else "missing")
                return j+1
            assert d.answer == response.units[j] and d.answer not in (0, ABSENT), (mode, i, j, d)
            h.append(d.answer)
            pairs.append((d.answer, d.answer))


def check_arm(tape, base, out, arm):
    boundary = boundaries(base, out/arm)
    responses, branches = recordings(out/arm, len(boundary))
    trace = list(traces(out/arm, responses["mixed"]))
    counts = recount(tape, cases(boundary, responses, branches))
    reader = Reader(base/"run"/arm, counts)
    total = 0
    for mode, i, h, r in cases(boundary, responses, branches):
        total += reader.check(mode, i, h, r, trace[i])
    return dict(responses=sum(map(len, responses.values())), branches=len(branches), decisions=total,
                distinct_trained_pairs_recounted=len(counts),
                recorded_replacements=sum(len(d.wins) for row in trace for d in row))


def main(tape, base, out, receipt):
    verify(tape, base, out)
    arms = {}
    for arm in PAIRS:
        arms[arm] = check_arm(tape, base, out, arm)
        print(arm, arms[arm], flush=True)
    save(receipt, dict(recordings=digest(out/"recordings.json"), arms=arms, reader=digest(Path(__file__)),
                       common=digest(HERE/"records.py"), path_reader=digest(DOC/"replay.py")))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB replay.py TAPE DOCUMENT_RUN_ROOT RECORDINGS NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
