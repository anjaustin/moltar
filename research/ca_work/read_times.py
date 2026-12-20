"""Independent offline reader. No circuit, compiler or benchmark imports."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
REPORTS = {
    "moto": "a1961712da3bab7701add9663bbdaffd7268ba054055d23e5461fc27379c2f4b",
    "crossover": "ccb7f20095b88e044aac427fd0256931fd4ee401ae0af20bf50edebccf1b53a0",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def answers(drives, j, policy):
    possible = set(range(8))
    output = []
    for d in drives:
        if policy != 2:
            possible = {i for i in possible if d >> i & 1 == d >> j & 1}
        if policy in (1, 3):
            continue
        for x in range(256):
            bits = {x >> i & 1 for i in possible}
            output.append("3" if len(bits) == 2 else str(1+bits.pop()))
    if policy in (1, 3):
        check(possible == {j}, "incorrect physical pin")
        output = [str(1+((x >> j) & 1)) for x in range(256)]*4
    return "".join(output)


def parse(raw, backward):
    lines = raw.decode("ascii").splitlines()
    check(len(lines) == 736, "wrong line count")
    drives = (240, 204, 170, 105) if backward else (170, 204, 240, 105)
    traces = {}
    for row in lines[:160]:
        fields = row.split()
        if fields[0] == "answers":
            _, policy, j, values = fields
            key = (int(policy), int(j))
            check(values == answers(drives, key[1], key[0]), "non-matching query response")
        else:
            check(fields[0] == "trace", "bad entry")
            key = tuple(map(int, fields[1:5]))
            values = tuple(fields[5:])
        check(key not in traces, "duplicate evidence")
        traces[key] = values
    for policy in range(4):
        for j in range(8):
            check(len(traces[policy, j]) == 1024, "missing responses")
            for r in range(2):
                check(traces[policy, r, 0, j] == traces[policy, r, 1, j], "executor disagreement")
            loose = traces[policy, int(backward), 0, j]
            tight = traces[policy, int(not backward), 0, j]
            check(tuple(int(a)-int(b) for a, b in zip(loose[1:], tight[1:])) ==
                  ((2415, 1610), (15, 10), (0, 0), (0, 0))[policy], "wrong activity difference")
    # Reconstruct the rotation by moving the front group to the back on odd
    # blocks, independently of the arithmetic used by the native driver.
    groups = [(p, m) for p in ("between", "late", "blank", "settled")
              for m in ("events", "scan", "mask")]
    panels = defaultdict(list)
    positions = Counter()
    for b in range(24):
        if b % 2:
            groups = groups[1:]+groups[:1]
        for i, key in enumerate(groups):
            times = []
            for j in range(2):
                pos = 2*i+j
                tag, block, slot, wall, cpu = lines[160+24*b+pos].split()
                check((tag, int(block), int(slot)) == ("ns", b, pos), "incorrect block")
                check(min(int(wall), int(cpu)) > 0, "nonpositive time")
                times.append((int(wall), int(cpu)))
                positions[key, j if b % 2 else 1-j, pos] += 1
            first, second = times if b % 2 else reversed(times)
            panels[key].append((first, second))
    check(len(positions) == 576 and set(positions.values()) == {1}, "unbalanced rotation")
    return panels


def read(folder):
    path = HERE / folder
    header = (path / "run.json").read_bytes()
    check(digest(header) == REPORTS[folder], "unexpected metadata")
    run = json.loads(header)
    raw = (path / "stdout.txt").read_bytes()
    check(digest(raw) == run["capture"] and digest(raw.partition(b"ns 0 0 ")[0]) == run["untimed_prefix"],
          "unexpected returned bytes")
    check(digest((HERE / "bench.c").read_bytes()) == run["source"], "C source changed")
    return parse(raw, folder == "crossover")


def summary(folder):
    panels = read(folder)
    lines = []
    for (p, m), pairs in panels.items():
        for timer, metric in enumerate(("wall", "thread")):
            a, b = zip(*[(x[timer], y[timer]) for x, y in pairs])
            d = [x-y for x, y in zip(a, b)]
            lines.append((p, m, metric, median(a), median(b), median(d), min(d), max(d),
                          sum(v > 0 for v in d), d.count(0)))
    return lines


if __name__ == "__main__":
    for name in REPORTS:
        print(name, "policy method clock straight reversed median_delta minimum maximum reversed_wins ties")
        for row in summary(name):
            print(*row)
        data = read(name)
        for p in ("between", "late", "blank", "settled"):
            pairs = zip(data[p, "events"], data[p, "scan"])
            print(p, "event faster than scan, both layouts:",
                  sum(a[0] < b[0] for x, y in pairs for a, b in zip(x, y)), "of 48")
