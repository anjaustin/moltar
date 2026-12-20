"""Read archived device bytes without importing compilers, simulators or plans.

The experiment's geometry and scoring positions are specified here directly.
The conventional baselines and information bound use raw labeled examples.
"""

import hashlib
import json
import lzma
import struct
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parent / "physical"
MANIFEST = "1352d360104c60982fd239652dddd13f3cddbf5047db359f3790a6fd989757e9"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def archive():
    data = (DATA / "manifest.json").read_bytes()
    check(hashlib.sha256(data).hexdigest() == MANIFEST, "manifest changed")
    files = json.loads(data)
    for path, digest in files.items():
        check(hashlib.sha256((DATA / path).read_bytes()).hexdigest() == digest, path)
    return len(files)


def ones(n):
    return f"{n:b}".count("1")


def aie():
    stats = Counter()
    responses, contexts = [], set()
    last = None
    for i, name in enumerate([f"tick-{j:02d}" for j in range(18)]+["remove-east", "repeat"]):
        _, line, data = lzma.decompress((DATA / (name+".xz")).read_bytes()).split(b"\n", 2)
        job = json.loads(line)
        check(len(data) == 1717200 and hashlib.sha256(data).hexdigest() == job["readback_sha256"], name)
        check(job["irq_before"] == 598+i and job["irq_after"] == 599+i and job["released"], "client status")
        # Raw luma: the two input bits are four units above neutral at
        # column 4*x+1 on consecutive rows 4*y and 4*y+1. No forward model.
        inputs = tuple(b"".join(data[k:k+480:4] for k in range(1+480*s, 172800, 1920))
                       for s in (0, 1))
        check(all(set(v) <= {128, 132} and len(v) == 10800 for v in inputs), "input alphabet")
        p, b = (bytes(int(v == 132) for v in row) for row in inputs)
        result = data[-172800:]
        new_p, new_b = result[0::16], result[1::16]
        if 0 < i < 18:
            check(b == last, "broken orientation chain")
            stats["returned_switches"] += len(b)
            check(p[:1440] == responses[-1][2][:1440], "altered free region")
        last = new_b
        for k in range(10800):
            w = k-1 if k % 120 else None
            s = k+120 if k < 10680 else None
            east = w is not None and p[w] == b[w] == 1 and name != "remove-east"
            north = s is not None and p[s] == 1 and b[s] == 0
            check(new_p[k] == (east or north) and new_b[k] == (p[k] != b[k]), "bad local outcome")
            stats["mergers"] += east and north
            if not i and w is not None and s is not None:
                contexts.add((p[k], b[k], p[w], b[w], p[s], b[s]))
        stats["site_updates"] += 10800
        stats["payload_bytes"] += len(data)
        responses.append((p, b, new_p, new_b, data))
    check(len(contexts) == 64, "incomplete contexts")
    stats["contexts"] = len(contexts)
    base, cut, again = (responses[j][-1] for j in (0, 18, 19))
    check(base == again, "changed repeat")
    for k, (a, b) in enumerate(zip(base, cut)):
        if a != b:
            check(k >= len(base)-172800 and k % 16 == 0 and (a, b) == (1, 0), "nonlocal response")
            stats["cut"] += 1
    for j in range(64):
        gate = (89-68-4*(j//30))*120+4*(j % 30)+2
        check(responses[5][2][gate] == responses[6][0][gate] == ((j//4) >> (j % 4)) & 1,
              "wrong gate")
        stats["gate_answers"] += 1
    for j in range(66):
        origin = (89-3*(j//3))*120+37*(j % 3)
        root = origin-120+35
        answer = responses[16][2][root]
        check(answer == responses[17][0][root], "query replaced")
        if j >= 64:
            check(answer == 1, "label control")
            continue
        xs = [sum(p[origin+7*r] << r for r in range(4)) for p, *_ in responses[:11:5]]
        x, y, q = xs
        check(q not in (x, y) and not (x & y) and (x | y) == 15-(j//4), "witness data")
        check(answer == bool(q & (j//4)), "unseen answer")
        stats["unseen"] += 1
        stats["ones"] += answer
        for r in range(4):
            k = origin+7*r+2
            for p, b, _, new, _ in responses[:18]:
                check(not (p[k] and b[k]) and b[k] <= new[k], "reactivation")
                stats["writes"] += p[k]
                stats["frozen_bit_ticks"] += b[k]
    return dict(stats)


def traces(path):
    raw = lzma.decompress((DATA / path).read_bytes()).partition(b"\n")[2]
    check(len(raw) == 7864320, "incomplete OpenCL capture")
    return tuple(struct.iter_unpack("<960I", raw))


def feedback():
    lanes = traces("gpu-confirm.xz")
    check(lanes == traces("gpu.xz"), "altered OpenCL repeat")
    results = {}
    for offset, mode in enumerate(("live", "no-return", "no-error")):
        stats = Counter()
        for i, prefix in enumerate(product(range(4), repeat=4)):
            words = lanes[256*offset+i]
            p = last = int(prefix[0] == 3)
            count = 0
            for j, ab in enumerate((*prefix[1:], 3, 3, 0)):
                t = 96+35*j
                e = int(ab == 3)
                issued = words[3*(t+1)] >> 3 & 1
                check(words[3*(t+5)] >> 1 & 1 == e, "sensor error")
                decision = words[3*(t+12)] >> 5 & 1
                new = e if e == last else p
                count = (count-(new != p)) % 4
                stats["checks"] += 1
                stats["repairs"] += decision
                stats["wrong_issued"] += issued != p
                stats["wrong_decisions"] += decision != (new != p)
                stats["wrong_counter"] += words[3*(t+34)+1] >> 16 != count
                for k in range(35):
                    active = words[3*(t+k)]
                    if k < 13 or not decision:
                        check(active < 64, "core activity while locked")
                        stats["locked_ticks"] += 1
                    stats["outside_flips"] += ones(active & 63)
                    stats["core_flips"] += ones(active >> 6)
                p, last = new, e
        results[mode] = dict(stats)
    return results


def truth(h, x):
    # Explicit raw coordinates, independent of the parity mask compiler.
    i, j = ((0, 3), (2, 3), (0, 1), (1, 2))[h]
    return int((x >> i) % 2 != (x >> j) % 2)


def parity():
    lanes = traces("parity/gpu.xz")
    stats = Counter()
    groups = defaultdict(Counter)
    first, second, whole = {}, {}, {}
    unseen_predictions = {}
    targets = range(4)
    mask = sum(1 << (5*j) for j in targets)
    for i, (h, a, b) in enumerate(product(targets, range(16), range(16))):
        y, z = truth(h, a), truth(h, b)
        words, cut = lanes[i], lanes[i+1024]
        # Even the intermediate fields must be identical under a change
        # of hidden target until a different label has actually entered.
        for table, key, end in ((first, a, 14), (second, (a, y, b), 40), (whole, (a, y, b, z), 276)):
            check(table.setdefault(key, words[:3*end]) == words[:3*end], "target leakage")
        mistakes = (words[3*13] >> 31 != y) + (words[3*39] >> 31 != z)
        stats[f"histories_{mistakes}_mistakes"] += 1
        survivors = [g for g in targets if (truth(g, a), truth(g, b)) == (y, z)]
        stats[f"histories_{len(survivors)}_survivors"] += 1
        old = 0
        for t in range(276):
            active, state, pending = words[3*t:3*t+3]
            written = active & mask
            check(not old & written and state & mask == old | written, "frozen record changed")
            check(not (cut[3*t] | cut[3*t+1]) & mask, "cut record active")
            check(not written or t in (18, 24, 44, 50), "wrong write time")
            check(pending & (mask << 1) == written << 1, "missing northbound write")
            stats["writes"] += ones(written)
            stats["frozen_bit_ticks"] += ones(old)
            stats["working_flips_after_write"] += ones(active & (old << 1))
            stats["other_flips"] += ones(active & ~mask)
            old |= written
        for x in range(16):
            pos = 3*(65+14*x)
            prediction, disabled = words[pos] >> 31, cut[pos] >> 31
            possible = {truth(g, x) for g in survivors}
            check(prediction == max(possible), "version-space mismatch")
            if x in (a, b):
                check(prediction == truth(h, x), "inconsistent with teaching")
                continue
            key = a, y, b, z, x
            label = truth(h, x)
            groups[key][label] += 1
            check(unseen_predictions.setdefault(key, prediction) == prediction, "unavailable side information")
            stats["unseen"] += 1
            stats["errors"] += prediction != label
            stats["cut_errors"] += disabled != label
            stats["first_consistent_errors"] += truth(survivors[0], x) != label
            stats["latest_only_errors"] += max(truth(g, x) for g in targets if truth(g, b) == z) != label
            stats["default_zero_errors"] += label
            stats["default_one_errors"] += 1-label
            if len(possible) == 1:
                stats["forced"] += 1
                stats["forced_errors"] += prediction != label
                stats["cut_forced_errors"] += disabled != label
                stats["forced_without_identification"] += len(survivors) > 1
    stats["transcripts"] = len(groups)
    stats["lower_bound"] = sum(min(c[0], c[1]) for c in groups.values())
    check(all(len(c) == 1 or c[0] == c[1] for c in groups.values()), "asymmetric ambiguity")
    check(stats["errors"] == stats["lower_bound"], "suboptimal answers")
    return dict(stats)


if __name__ == "__main__":
    print(archive(), "verified archive entries")
    print(json.dumps({"aie": aie(), "controller": feedback(), "parity": parity()}, indent=2))
