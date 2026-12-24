"""Rebuild every committed training answer with separate arithmetic.

The native trainer opens addresses on disagreement and redistributes earlier
occurrences. This replay uses the final address graph only as an index. It
counts each event on every history suffix from that suffix's first occurrence
and hides the child of an address until the address has two outcomes. The
selection and credit rules are written as plain comparisons.

    python -IB replay.py TAPE RUN NEW_RECEIPT
"""
from collections import Counter
from pathlib import Path
import struct
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"plasticity"), str(HERE)]
from stream import digest, load, save
import build as sealed

ABSENT = 2**32-1
INHERIT, MODE, RECENT, ERRMODE = range(4)


def block(stream, stride):
    n, = struct.unpack("<Q", stream.read(8))
    data = memoryview(stream.read(4*n*stride)).cast("I")
    assert len(data) == n*stride
    return data


def state(folder):
    with (folder/"state.bin").open("rb") as f:
        depth, = struct.unpack("<I", f.read(4))
        cells = block(f, 8)
        return dict(depth=depth, cells=cells, totals=block(f, 1), err=block(f, 4), recent=block(f, 1),
                    policy=block(f, 4), edges=block(f, 4), previous=block(f, 1))


def leader(scores, avail):
    for l in range(4):
        if avail >> l & 1 and scores[l] >= 2 and all(
                j == l or not avail >> j & 1 or scores[l]-2 >= scores[j] for j in range(4)):
            return l
    return None


def rebuild(tape, folder, mask):
    s = state(folder)
    cells = s["cells"]
    n = len(cells)//8
    children = {(cells[8*k] << 32) | cells[8*k+1]: k for k in range(1, n)}
    counts, first, visits = {}, {}, [0]*n
    best, peak = [ABSENT]*n, [0]*n
    recent, err_best, err_peak, err_first, err_total = [ABSENT]*n, [ABSENT]*n, [0]*n, [0]*n, [0]*n
    err_counts = {}
    policy = [[0]*4 for _ in range(n)]
    pooled = [[0]*4 for _ in range(8192)]
    labels = memoryview((tape/"train.bin").read_bytes()).cast("I")
    committed = memoryview((folder/"answers.bin").read_bytes()).cast("I")
    width = lambda v: v.bit_length()
    stats = Counter()

    def suffixes(h, reading=False):
        node = 0
        for x in reversed(h):
            node = children.get((node << 32) | x, 0)
            if not node:
                return
            # The trainer creates an address while consuming the event that
            # first needs it, so no prediction can read it on that event.
            if reading and not visits[node]:
                return
            yield node

    def tally(node, y, t):
        key = (node << 32) | y
        c = err_counts.get(key, 0)+1
        err_counts[key] = c
        first.setdefault((1 << 64) | key, t)
        if c > err_peak[node] or (c == err_peak[node] and first[(1 << 64) | key] < err_first[node]):
            err_best[node], err_peak[node], err_first[node] = y, c, first[(1 << 64) | key]
        err_total[node] += 1

    # Each row begins with the trainer's boundary marker, which has its own address.
    history = [0]
    for t, y in enumerate(labels, 1):
        path = []
        running = ABSENT
        for node in suffixes(history, reading=True):
            values = [running, best[node], recent[node], err_best[node]]
            deeper = cells[8*node] != 0
            avail = ((deeper and running != ABSENT) | (best[node] != ABSENT) << 1
                     | (recent[node] != ABSENT) << 2 | (err_total[node] != 0) << 3)
            support = counts.get((node << 32) | running, 0) if deeper and running != ABSENT else 0
            cls = (not deeper) | width(visits[node]) << 1 | width(support) << 7
            choice = leader(policy[node], avail)
            if choice is None:
                choice = leader(pooled[cls], avail)
                source = 1
                if choice is None:
                    choice, source = (MODE if not deeper else INHERIT), 2
            else:
                source = 0
            path.append((node, running, cls, values, avail))
            stats["source", source] += 1
            stats["selected", choice] += 1
            running = values[choice]
            if visits[node] == peak[node]:  # One outcome so far: its child stays hidden.
                break
        assert running == committed[t-1], (t, running, committed[t-1])
        stats["events"] += 1
        stats["hits"] += running == y
        for node, inherited, cls, values, avail in path:
            present = [j for j in range(4) if avail >> j & 1]
            if y not in {values[j] for j in present} or len({values[j] for j in present}) < 2:
                continue
            stats["decisive"] += 1
            for j in present:
                if values[j] == y:
                    stats["credits"] += 1
                    if not mask & 2:
                        policy[node][j] += 1
                    if not mask & 1:
                        pooled[cls][j] += 1
            # Every decisive contest counts once in the native record.
        for node, inherited, *_ in path:
            recent[node] = y
            if inherited != y:
                tally(node, y, t)
        # Count on every existing suffix from its first occurrence.
        for node in suffixes(history):
            visits[node] += 1
            key = (node << 32) | y
            c = counts.get(key, 0)+1
            counts[key] = c
            if c == 1:
                first[key] = t
            if c > peak[node] or (c == peak[node] and first[key] < first[(node << 32) | best[node]]):
                best[node], peak[node] = y, c
        if y:
            history.append(y)
        else:
            history = [0]
    # The final records must also agree, address by address.
    assert best[1:] == list(cells[8+2::8]) and peak[1:] == list(cells[8+3::8])
    assert visits == list(s["totals"]) and len(counts) == len(s["edges"])//4-1
    edges = s["edges"]
    for k in range(1, len(edges)//4):
        cell, target, count, began = edges[4*k:4*k+4]
        assert counts[(cell << 32) | target] == count and first[(cell << 32) | target] == began
    assert recent[1:] == list(s["recent"][1:])
    assert all(list(s["policy"][4*k:4*k+4]) == policy[k] for k in range(n))
    with (folder/"pooled.bin").open("rb") as f:
        saved = block(f, 4)
    assert all(list(saved[4*k:4*k+4]) == pooled[k] for k in range(8192))
    e = s["err"]
    assert all(tuple(e[4*k:4*k+4]) == (err_best[k], err_peak[k], err_first[k], err_total[k]) for k in range(n))
    return dict(events=stats["events"], hits=stats["hits"], credits=stats["credits"],
                decisive=stats["decisive"], source=[stats["source", k] for k in range(3)],
                selected=[stats["selected", k] for k in range(4)], addresses=n-1)


def main(tape, run, out):
    started = perf_counter_ns()
    seal = sealed.verify_seal(tape, run)
    result = {}
    for name in ("blank", "address-only", "pooled-only", "learned"):
        arm = seal["arms"][name]
        stats = rebuild(tape, run/name, arm["mask"])
        assert stats["events"] == arm["stats"]["events_first"]+arm["stats"]["events_second"]
        assert stats["hits"] == arm["stats"]["hits_first"]+arm["stats"]["hits_second"]
        assert stats["credits"] == arm["stats"]["fabric"]["credits"]
        assert stats["decisive"] == arm["stats"]["fabric"]["decisive"]
        assert stats["source"] == arm["stats"]["fabric"]["source"]
        assert stats["selected"] == arm["stats"]["fabric"]["chosen"]
        result[name] = stats
        print(name, stats, flush=True)
    save(out, dict(arms=result, reader=digest(Path(__file__)), sealed=digest(run/"sealed.json"),
                   elapsed_ns=perf_counter_ns()-started))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB replay.py TAPE RUN NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
