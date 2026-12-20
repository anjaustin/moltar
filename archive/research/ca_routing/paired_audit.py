"""Read the two-tick captures directly, then test isolation beyond the observation.

Standard library only. No prediction, simulator, coefficient or compiler imports.
Coordinates use 120-bit rows, starting at the southwest corner.
"""

import hashlib
import json
import lzma
from collections import Counter
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parent / "paired"
MANIFEST = "9372da701b2072493bd728ee4ac379ab8c1dfcba7c435d4e7dc9f27a0b34c291"
ALL = (1 << 10800)-1
WEST = sum(1 << (120*y) for y in range(90))
EAST = WEST << 119
TILE = sum(2047 << (120*y) for y in range(11))
RECORDS = (1 << (8*120+2)) | (1 << (2*120+8))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def count(mask):
    return f"{mask:b}".count("1")


def archive():
    raw = (DATA / "manifest.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == MANIFEST, "manifest changed")
    files = json.loads(raw)
    for name, digest in files.items():
        check(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name)
    return len(files)


def bitplane(values, mask=1):
    return sum(1 << ((89-i//120)*120+i % 120) for i, v in enumerate(values) if v & mask)


def tick(bits, active):
    w = ((bits & active) << 1) & (ALL ^ WEST)
    s = ((active & ~bits) << 120) & ALL
    return bits ^ active, w, s


def decode(body):
    """The 4:1 luma encoding has zero low digits in both input planes."""
    check(len(body) == 1717200, "truncated payload")
    x = bytearray()
    for row in range(0, 172800, 1920):
        x.extend(body[row:row+480:4])
        check(body[row+1:row+480:4] == bytes([128])*120 and
              body[row+480:row+960:4] == bytes([160])*120 and
              body[row+481:row+960:4] == bytes([128])*120, "bad input constants")
    check(set(x) <= set(range(128, 160, 4)), "unrecognized input")
    out = body[-172800:]
    check(all(out[16*i+4] == out[16*i]+out[16*i+1] for i in range(10800)), "bad packed switch")
    check(all(max(out[j::16]) <= int(j < 7) for j in range(16) if j != 4), "unexpected channels")
    return x, tuple(bitplane(out[j::16]) for j in range(7))


def measure():
    stats = Counter()
    bodies = []
    for i, name in enumerate([f"pair-{j:02d}" for j in range(5)]+["disable-east", "repeat"]):
        _, line, body = lzma.decompress((DATA / (name+".xz")).read_bytes()).split(b"\n", 2)
        job = json.loads(line)
        check(job["readback_sha256"] == hashlib.sha256(body).hexdigest() and job["released"] and
              (job["irq_before"], job["irq_after"]) == (618+i, 619+i), "bad completion")
        bodies.append(body)
        stats["payload_bytes"] += len(body)
    base, cut, again = bodies[0], bodies[5], bodies[6]
    check(base == again and len(base) == len(cut), "changed repeat or length")
    for k, (a, b) in enumerate(zip(base, cut)):
        if a != b:
            check(k >= len(base)-172800 and k % 16 == 2 and (a, b) == (1, 0), "nonlocal change")
            stats["changed"] += 1
    check(not any(cut[-172800+2::16]), "east departures remain")
    trace = []
    last = None
    for i, body in enumerate(bodies[:5]):
        x, (p1, b1, e1, n1, b2, e0, n0) = decode(body)
        b, w, s = (bitplane(x, m) for m in (16, 4, 8))
        if last is not None:
            check(last == (b, w, s), "the next input was not wired from the returned bits")
            stats["input_sites_checked"] += 10800
        else:
            stats["contexts"] = len({(x[k], x[k-1], x[k+120]) for k in range(10680) if k % 120})
        p = w | s
        check((e0, n0) == (p & b, p & ~b), "wrong first departures")
        turn, west, south = tick(b, p)
        check((b1, p1) == (turn, west | south), "wrong intermediate state")
        check((e1, n1) == (b1 & p1, ~b1 & p1) and b2 == b1 ^ p1, "wrong second action")
        # Use the measured channels themselves for continuity at the next boundary.
        last = b2, (e1 << 1) & (ALL ^ WEST), (n1 << 120) & ALL
        trace.extend(((b, p), (b1, p1)))
        stats["updates"] += 21600
        stats["departures"] += count(p)+count(p1)
        stats["twice_visited"] += count(p & p1)
        stats["first_tick_mergers"] += count(west & south)
        stats["second_tick_mergers"] += count(last[1] & last[2])
        if not i:
            stats["first_frame_restored_by_two_visits"] = count(p & p1)
    trace.append((last[0], last[1] | last[2]))
    return trace, dict(stats)


def offset(col, row):
    return 11*col+1320*row


def score(trace):
    answers = {}
    stats = Counter()
    initial = trace[0][0] & TILE
    for col, row in product(range(8), repeat=2):
        q, cut = col % 4, col >= 4
        x, y = row % 4, row >= 4
        shift = offset(col, row)
        bits = (trace[0][0] >> shift) & TILE
        check(bits == initial ^ (RECORDS if cut else 0), "example-dependent switch initialization")

        def pulse(t, i, j, start=shift):
            return (trace[t][1] >> (start+120*j+i)) & 1

        check(count(trace[0][1] & (TILE << shift)) == count(x)+count(q)+2*int(not y),
              "unexpected additional input")
        for j in (0, 1):
            teacher, gate, record, copy, query = ((0, 8), (1, 8), (2, 8), (3, 8), (3, 4))
            if j:
                teacher, gate, record, copy, query = (p[::-1] for p in (teacher, gate, record, copy, query))
            a, v = (x >> j) & 1, (q >> j) & 1
            written = a and not y
            check((pulse(0, *gate), pulse(0, *teacher), pulse(0, *query)) == (a, 1-y, v), "wrong stimuli")
            check(pulse(1, *gate) == 1-y, "bad delay")
            check([t for t in range(10) if pulse(t, *record)] == ([2] if written else []),
                  "wrong record activity")
            check((pulse(3, *copy), pulse(4, *copy)) == (written and not cut, v), "wrong write or read")
            stats["diverted_writes" if cut else "intact_writes"] += written
            stats["frozen_bit_ticks"] += 7*written
        check(pulse(8, 8, 8) == bool(x and not y and not cut), "incorrect early signal")
        answer = pulse(9, 8, 8)
        check(answer == bool(q & ~(x if not y and not cut else 0)), "wrong disjunction update")
        answers[x, y, q, cut] = answer
        stats["trials"] += 1
    # The same physical answer can be scored against several compatible
    # targets. This is a reweighting of the observed trials.
    for x, y, q in product(range(4), range(2), range(4)):
        pred, disabled = (answers[x, y, q, c] for c in (False, True))
        stats["changed_answers"] += pred != disabled
        targets = [g for g in range(4) if bool(g & x) == y]
        if x == q or not targets:
            continue
        labels = [bool(g & q) for g in targets]
        stats["distinct_unseen"] += 1
        stats["weighted_floor"] += min(labels.count(0), labels.count(1))
        for label in labels:
            stats["weighted_unseen"] += 1
            stats["weighted_errors"] += pred != label
            stats["weighted_diverted_errors"] += disabled != label
            if len(set(labels)) == 1:
                stats["weighted_forced"] += 1
                stats["weighted_forced_errors"] += pred != label
                stats["weighted_diverted_forced_errors"] += disabled != label
    return dict(stats)


def continue_on_cpu(state, records, written, t=10):
    bits, active = state
    touched = 0
    first = None
    while active:
        check(t < 209, "open-grid drain bound violated")
        touched |= active & records
        if first is None and touched & written:
            first = t
        bits, west, south = tick(bits, active)
        active = west | south
        t += 1
    return {"drain": t, "late_records": count(touched), "reactivated": count(touched & written),
            "first_reactivation": first}


def isolation(trace):
    """CPU counterfactuals, starting from actual switch and pulse maps."""
    records = sum(RECORDS << offset(i, j) for i, j in product(range(8), repeat=2))
    written = trace[2][1] & records
    dense = continue_on_cpu(trace[10], records, written)
    drains = []
    diagonal = sum(RECORDS << offset(i, 7-i) for i in range(8))
    # Transplant each observed row onto one diagonal. No new clocked pulses,
    # isolation masks or routing interventions, including during drain.
    for row in range(8):
        def move(value, source=row):
            return sum(((value >> offset(i, source)) & TILE) << offset(i, 7-i) for i in range(8))

        mask = sum(TILE << offset(i, 7-i) for i in range(8))
        b, p = map(move, trace[0])
        for observed, active in trace[:10]:
            check((b & mask, p & mask) == (move(observed), move(active)), "transplant changed trial")
            b, west, south = tick(b, p)
            p = west | south
        result = continue_on_cpu((b, p), diagonal, move(written))
        check(not result["late_records"], "diagonal interference")
        drains.append(result["drain"])
    return {"dense": dense, "diagonal_drains": drains}


if __name__ == "__main__":
    print(archive(), "verified archive entries")
    observed, totals = measure()
    print(json.dumps({"physical": totals, "learners": score(observed), "cpu": isolation(observed)}, indent=2))
