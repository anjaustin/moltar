"""Build the fixed clock or check a complete capture offline. No ADB path."""

import argparse
import json
import subprocess
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import median

from attack import HERE, PATTERNS, response, source_check
from bench import FLAGS, MASK, render, sha
from circuit import Engine, count, launch, lesson, outputs, reader, require, sweep, word

WORK = ("ordered", "shuffled", "restricted", "postponed")
METHOD = ("events", "scan", "mask", "fixed")
CAPTURE = HERE / "moto"


def fixed():
    """Generate straight-line C for the original eleven ticks and all 28 copies."""
    q, tap = reader(8)
    lines = ["static inline int fixed_run(Plane *bits, Plane input_bits, Proof *p) {",
             "    Plane b = *bits, pending = 0, a = 0;",
             f"    Plane drive[{len(q.base)}] = {{input_bits, input_bits}};"]
    for t in range(len(q.base)):
        lines += [
            f"    if (p) CHECK(!(pending & drive[{t}]));",
            f"    a = pending | drive[{t}];",
            "    pending = transit(a, b);",
            "    if (p) {",
            "        CHECK(!(a & b & RECORDS));",
            "        add(p, a); add(p, a ^ b); add(p, pending);",
            "        p->visits += __builtin_popcountll((U64)a)+__builtin_popcountll((U64)(a >> 64));",
            "    }",
            "    b ^= a;",
        ]
        for k, src, later, dst in q.links:
            if k == t:
                lines += [f"    drive[{later}] |= ((a >> {src}) & 1) << {dst};",
                          f"    if (p) p->copies += (a >> {src}) & 1;"]
    lines += ["    if (p) CHECK(!pending);", "    *bits = b;", f"    return (a >> {tap}) & 1;", "}"]
    return ("\n".join(lines)+"\n").encode()


def sources():
    return {"trial.c": sha((HERE / "trial.c").read_bytes()), "schedule.h": sha(render()),
            "fixed.h": sha(fixed()), "bench.c": sha((HERE.parent / "ca_work" / "bench.c").read_bytes())}


def build(folder, cc, sanitize):
    source_check()
    folder.mkdir(exist_ok=False)
    (folder / "schedule.h").write_bytes(render())
    (folder / "fixed.h").write_bytes(fixed())
    dest = folder / "trial"
    flags = list(FLAGS)
    if sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    subprocess.run([cc, *flags, "-I", folder, HERE / "trial.c", "-o", dest], check=True)
    print(sources(), "binary", sha(dest.read_bytes()))


def shuffle(n, seed):
    v = list(range(n))
    for i in range(n-1, 0, -1):
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        j = seed % (i+1)
        v[j], v[i] = v[i], v[j]
    return v, seed


@lru_cache(maxsize=8)
def questions(w, order):
    seed = 0x37b41825
    sequences = []
    for _ in range(4):
        if w == 1:
            xs, seed = shuffle(256, seed)
        elif w == 2:
            xs = [word(x, order) for x in (15, 90, 165, 240)]*64
        else:
            xs = list(range(256))
        sequences.append(xs)
    return sequences


@lru_cache(maxsize=64)
def query(w, order, r, k):
    q, taps = sweep(r)
    drives = [0]*len(q.base)
    for i, x in enumerate(questions(w, order)[k]):
        for rail in range(2):
            t = 22*i+11*rail
            drives[t] = drives[t+1] = launch(word(x ^ (255*rail), r))
    return Engine(q), drives, taps


def prediction(w, order, r, j):
    """Rebuild the complete block-zero trace from Python bit planes."""
    state = checksum = hits = copies = 0
    out = bytearray()

    def play(engine, drives=None):
        nonlocal state, checksum, hits, copies
        tr = engine.run(state, inputs=drives)
        for s in tr:
            for value in s:
                checksum = ((checksum ^ (value & MASK))*1099511628211) & MASK
                checksum = ((checksum ^ (value >> 64))*1099511628211) & MASK
            hits += count(s.active)
        copies += sum(tr[link.tick].active >> link.site & 1 for link in engine.program.links)
        state = tr[-1].bits
        return tr

    pins = set(range(8))
    for t, i in enumerate((2, 1, 0, 3) if order else range(4)):
        d = PATTERNS[i]
        pins = {h for h in pins if (d >> h ^ d >> j) & 1 == 0}
        play(Engine(lesson(word(d, r), (d >> j) & 1)))
        if w == 3 and t < 3:
            continue
        for k in range(4) if w == 3 else (t,):
            eng, drives, taps = query(w, order, r, k)
            vals = outputs(play(eng, drives), taps)
            require(vals == bytes(response(pins, x) for x in questions(w, order)[k]), "wrong Python reference")
            out.extend(vals)
    return f"check {w} {order} {r} {j} {checksum:016x} {hits} {copies} {state:032x} "+"".join(map(str, out))


@lru_cache(maxsize=1)
def prefix():
    records = [prediction(*key) for key in product(range(4), range(2), range(2), range(8))]
    for w, o, j in product(range(4), range(2), range(8)):
        a, b = [records[w*32+o*16+r*8+j].split() for r in (o, 1-o)]
        require(a[-1] == b[-1], "unmatched service")
        require([int(a[i])-int(b[i]) for i in (6, 7)] == ([2415, 1610] if w < 2 else [15, 10]),
                "wrong comparison")
    return ("\n".join(records)+"\n").encode()


def times(body):
    lines = body.decode("ascii").splitlines()
    require(len(lines) == 24*64, "bad panel count")
    panels = defaultdict(list)
    for b in range(24):
        groups, _ = shuffle(32, 0xa9c27f0e+b)
        for i in range(64):
            tag, block, pos, group, layout, wall, cpu = lines[64*b+i].split()
            g = groups[i//2]
            r = (b+1+i+g) % 2
            require([tag, block, pos, group, layout] == ["ns", *map(str, (b, i, g, r))], "bad panel order")
            require(min(int(wall), int(cpu)) > 0, "invalid duration")
            panels[g//8, g//4 % 2, g % 4, r].append((int(wall), int(cpu)))
    require(len(panels) == 64 and all(len(x) == 24 for x in panels.values()), "incomplete block")
    return panels


def audit(data):
    require(data.startswith(prefix()), "native preflight differs from Python")
    return times(data[len(prefix()):])


def replay():
    from handset import CLIENT, METADATA, PREDICTED, SOURCES
    source_check()
    raw = (CAPTURE / "run.json").read_bytes()
    require(sha(raw) == METADATA, "new evidence metadata mismatch")
    run = json.loads(raw)
    data = (CAPTURE / "stdout.txt").read_bytes()
    require(sha(data) == run["capture"] and sha(prefix()) == run["prefix"] == PREDICTED and
            run["client"] == CLIENT and run["sources"] == SOURCES == sources(), "new evidence mismatch")
    return audit(data)


def stats(panels, a, b, clock=0):
    """Positive differences mean b was faster."""
    x, y = ([p[clock] for p in panels[key]] for key in (a, b))
    diffs = [i-j for i, j in zip(x, y)]
    return (median(x), median(y), median(diffs), min(diffs), max(diffs),
            sum(d > 0 for d in diffs), diffs.count(0), median(diffs[::2]), median(diffs[1::2]))


def summarize(panels):
    print("stream order method clock spread grouped delta min max grouped_wins ties even_delta odd_delta")
    for w, o, m, t in product(range(4), range(2), range(4), range(2)):
        print(WORK[w], o, METHOD[m], ("wall", "thread")[t],
              *stats(panels, (w, o, m, o), (w, o, m, 1-o), t))
    for w, (m1, m2) in product(range(4), ((0, 1), (0, 3), (1, 3), (3, 2))):
        rows = [stats(panels, (w, o, m1, r), (w, o, m2, r)) for o, r in product(range(2), repeat=2)]
        print(WORK[w], METHOD[m2], "faster than", METHOD[m1], "wall", sum(row[5] for row in rows),
              "/ 96; ties", sum(row[6] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--cc", default="clang")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.build:
        build(args.build, args.cc, args.sanitize)
    else:
        summarize(audit(args.read.read_bytes()) if args.read else replay())
