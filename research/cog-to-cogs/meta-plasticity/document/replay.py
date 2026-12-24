"""Rebuild every committed answer of the document-prefix arm independently.

The native fabric opens addresses on disagreement, redistributes earlier
occurrences and records pair outcomes after the current input. This replay
uses the final address graph and final pair keys only as indexes. It counts
each event on every reachable suffix, hides children until they have two
outcomes, rebuilds every pair's outcome record and challenges the path
answer through the class scores using plain comparisons.

    python -IB replay.py TAPE RUN NEW_RECEIPT
"""
from collections import Counter
from pathlib import Path
import importlib.util
import struct
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
META = HERE.parent
sys.path[:0] = [str(META.parent/"plasticity"), str(HERE), str(META)]
from stream import digest, load, save

_spec = importlib.util.spec_from_file_location("document_build", HERE/"build.py")
sealed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sealed)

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


def document(folder):
    with (folder/"document.bin").open("rb") as f:
        return dict(keys=block(f, 2), pairs=block(f, 4), edges=block(f, 4), doc=block(f, 4))


def leader(scores, avail):
    for l in range(4):
        if avail >> l & 1 and scores[l] >= 2 and all(
                j == l or not avail >> j & 1 or scores[l]-2 >= scores[j] for j in range(4)):
            return l
    return None


def rebuild(tape, folder, mask, events):
    s, d = state(folder), document(folder)
    cells = s["cells"]
    n = len(cells)//8
    children = {(cells[8*k] << 32) | cells[8*k+1]: k for k in range(1, n)}
    counts, first, visits = {}, {}, [0]*n
    best, peak = [ABSENT]*n, [0]*n
    recent, err_best, err_peak, err_first, err_total = [ABSENT]*n, [ABSENT]*n, [0]*n, [0]*n, [0]*n
    err_counts = {}
    policy = [[0]*4 for _ in range(n)]
    pooled = [[0]*4 for _ in range(8192)]
    labels = memoryview((tape/"train.bin").read_bytes()).cast("I")[:events]
    committed = memoryview((folder/"answers.bin").read_bytes()).cast("I")
    width = lambda v: v.bit_length()
    stats = Counter()

    # Pair outcomes keyed by (earlier kept unit, current input). Pair ids
    # are assigned by first occurrence, independently of the saved ids.
    pair_keys = [0]  # Dummy entry at id 0, matching the saved layout.
    pair_ids = {}
    pair_counts, pair_first = {}, {}
    pair_best, pair_peak, pair_first_best, pair_total = [ABSENT], [0], [0], [0]
    pair_edges_order = []
    doc_scores = [[0, 0] for _ in range(8192)]
    kept = []

    def remember(unit):
        if not unit or unit == ABSENT:
            return
        if unit in kept:
            kept.remove(unit)
        kept.insert(0, unit)
        if len(kept) > 16:
            kept.pop()

    def suffixes(h, reading=False):
        node = 0
        for x in reversed(h):
            node = children.get((node << 32) | x, 0)
            if not node:
                return
            # An address is created while consuming the event that first
            # needs it, so no prediction can read it on that event.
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

    def pair_tally(u, x, y, t):
        key = (u << 32) | x
        pid = pair_ids.get(key)
        if pid is None:
            pid = len(pair_keys)
            pair_ids[key] = pid
            pair_keys.append(key)
            pair_best.append(ABSENT)
            pair_peak.append(0)
            pair_first_best.append(0)
            pair_total.append(0)
        outcome = (pid << 32) | y
        c = pair_counts.get(outcome, 0)+1
        pair_counts[outcome] = c
        if c == 1:
            pair_first[outcome] = t
            pair_edges_order.append(outcome)
        pair_total[pid] += 1
        if c > pair_peak[pid] or (c == pair_peak[pid] and pair_first[outcome] < pair_first_best[pid]):
            pair_best[pid], pair_peak[pid], pair_first_best[pid] = y, c, pair_first[outcome]

    # Each row begins with the trainer's boundary marker, which has its own address.
    history = [0]
    for t, y in enumerate(labels, 1):
        path = []
        pending = []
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
        x = history[-1]
        if running != ABSENT and x and x != ABSENT:
            for k, u in enumerate(kept):
                pid = pair_ids.get((u << 32) | x)
                if pid is None:
                    continue
                proposal = pair_best[pid]
                if proposal == ABSENT or proposal == running:
                    continue
                cls = int(k == 0) | width(pair_total[pid]) << 1 | width(
                    pair_counts.get((pid << 32) | running, 0)) << 7
                scores = doc_scores[cls]
                stats["challenges"] += 1
                pending.append((cls, running, proposal))
                if leader([scores[0], scores[1], 0, 0], 3) == 1:
                    stats["accepted"] += 1
                    running = proposal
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
        for node, inherited, *_ in path:
            recent[node] = y
            if inherited != y:
                stats["tallies"] += 1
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
        for cls, incumbent, proposal in pending:
            if y != incumbent and y != proposal:
                continue
            stats["challenge_decisive"] += 1
            doc_scores[cls][int(y == proposal)] += 1
        if x and x != ABSENT:
            for u in kept:
                pair_tally(u, x, y, t)
        if y:
            remember(x)
            history.append(y)
        else:
            kept.clear()
            history = [0]

    # Address records must agree, address by address.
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

    # Document pair records, outcomes and class scores must agree.
    saved_keys = [(d["keys"][2*k] << 32) | d["keys"][2*k+1] for k in range(len(d["keys"])//2)]
    assert pair_keys == saved_keys
    saved_pairs = d["pairs"]
    assert len(saved_pairs)//4 == len(pair_keys)
    for k in range(1, len(pair_keys)):
        assert tuple(saved_pairs[4*k:4*k+4]) == (pair_best[k], pair_peak[k], pair_first_best[k], pair_total[k])
    saved_edges = d["edges"]
    assert len(saved_edges)//4-1 == len(pair_counts) == len(pair_edges_order)
    for k in range(1, len(saved_edges)//4):
        cell, target, count, began = saved_edges[4*k:4*k+4]
        key = (cell << 32) | target
        assert key == pair_edges_order[k-1] and pair_counts[key] == count and pair_first[key] == began
    assert len(d["doc"]) == 8192*4
    for k in range(8192):
        assert [d["doc"][4*k], d["doc"][4*k+1]] == doc_scores[k] and d["doc"][4*k+2] == 0 and d["doc"][4*k+3] == 0

    return dict(events=stats["events"], hits=stats["hits"], credits=stats["credits"],
                decisive=stats["decisive"], tallies=stats["tallies"],
                gated_addresses=sum(v != 0 for v in err_total),
                gated_edges=len(err_counts),
                scored_addresses=sum(any(row) for row in policy),
                scored_classes=sum(any(row) for row in pooled),
                source=[stats["source", k] for k in range(3)],
                selected=[stats["selected", k] for k in range(4)],
                addresses=n-1, edges=len(counts),
                pairs=len(pair_keys)-1, pair_edges=len(pair_counts),
                challenges=stats["challenges"], accepted=stats["accepted"],
                challenge_decisive=stats["challenge_decisive"],
                scored_challenge_classes=sum(any(row) for row in doc_scores))


def main(tape, run, out):
    started = perf_counter_ns()
    seal = sealed.verify_seal(tape, run)
    name = "document-prefix"
    arm = seal["arms"][name]
    stats = rebuild(tape, run/name, arm["mask"], arm["stats"]["events_first"])
    fabric = arm["stats"]["fabric"]
    assert stats["events"] == arm["stats"]["events_first"]+arm["stats"]["events_second"]
    assert stats["hits"] == arm["stats"]["hits_first"]+arm["stats"]["hits_second"]
    for key in ("credits", "decisive", "tallies", "gated_addresses", "gated_edges", "addresses",
                "pairs", "pair_edges", "challenges", "accepted", "challenge_decisive",
                "scored_challenge_classes", "scored_addresses", "scored_classes"):
        assert stats[key] == fabric[key], (key, stats[key], fabric[key])
    assert stats["edges"] == fabric["edges"]
    assert stats["source"] == fabric["source"] and stats["selected"] == fabric["chosen"]
    save(out, dict(arm=name, stats=stats, reader=digest(Path(__file__)),
                   sealed=digest(run/"sealed.json"), elapsed_ns=perf_counter_ns()-started))
    print(name, stats)
    print("Saved", digest(out))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB replay.py TAPE RUN NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
