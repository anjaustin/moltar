"""Offline checks for the follow-up CPU controls."""

import argparse
import json
import subprocess
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from attack import HERE, PATTERNS, response, source_check
from bench import FLAGS, MASK, render, sha
from circuit import (
    Engine,
    Program,
    count,
    launch,
    lesson,
    outputs,
    require,
    sweep,
    word,
)
from trial import stats

CAPTURE = HERE / "isolation"
NAMES = ("one", "one+zero", "two", "two+zero", "long-straight", "long-reversed",
         "short-straight", "short-reversed")


def sources():
    return {"pairs.c": sha((HERE / "pairs.c").read_bytes()), "schedule.h": sha(render()),
            "bench.c": sha((HERE.parent / "ca_work" / "bench.c").read_bytes())}


def build(folder, cc, sanitize):
    source_check()
    folder.mkdir(exist_ok=False)
    (folder / "schedule.h").write_bytes(render())
    flags = list(FLAGS)
    if sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    subprocess.run([cc, *flags, "-I", folder, HERE / "pairs.c", "-o", folder / "pairs"], check=True)
    print(sources(), "binary", sha((folder / "pairs").read_bytes()))


@lru_cache(maxsize=2)
def clock(length):
    q, taps = sweep(False)
    p = Program(q.boards, q.base[:22*length], tuple(w for w in q.links if w.tick < 22*length))
    return Engine(p), taps[:2*length]


def prediction(s, j):
    g, side = divmod(s, 2)
    test, high_first = divmod(g, 2)
    between = test < 4
    reverse = high_first ^ side if between else test % 2
    n = 1+test//2 if between else 2+2*side
    length = 16 if test >= 6 else 1024
    state = hits = copies = checksum = 0

    def play(engine, drives=None, timed=True):
        nonlocal state, hits, copies, checksum
        tr = engine.run(state, drives)
        state = tr[-1].bits
        if timed:
            for t in tr:
                hits += count(t.active)
                for v in t:
                    for part in (v & MASK, v >> 64):
                        checksum = (checksum ^ part)*1099511628211 & MASK
            copies += sum(tr[w.tick].active >> w.site & 1 for w in engine.program.links)
        return tr

    pins = set(range(8))
    for i in range(n):
        d = word(PATTERNS[i], high_first)
        y = d >> j & 1
        pins = {k for k in pins if d >> k & 1 == y}
        play(Engine(lesson(word(d, reverse), y)), timed=not between)
    if n == 1:
        words = [15, 90, 165, 240]
    elif between:
        words = [x for x in range(256) if (x >> 4) ^ (x & 15) == 15]
    else:
        words = [x for x in range(256) if x >> 4 == x & 15]
    xs = [word(words[i % len(words)], high_first) for i in range(length)]
    if between and test % 2:
        xs[63::64] = [0]*16
    drives = []
    for x in xs:
        for v in (x, 255-x):
            u = launch(word(v, reverse))
            drives.extend([u, u]+[0]*9)
    engine, taps = clock(min(256, length))
    step = len(engine.program.base)
    out = b"".join(outputs(play(engine, drives[i:i+step]), taps) for i in range(0, len(drives), step))
    require(out == bytes(response(pins, x) for x in xs), "wrong reference")
    if between:
        require(out.count(3) == 1024-16*(test % 2), "unexpected coverage")
    else:
        require(out == bytes(1+(x >> j & 1) for x in xs), "wrong determined answer")
    return f"check {s} {j} {checksum:016x} {hits} {copies} {state:032x} "+"".join(map(str, out))


@lru_cache(maxsize=1)
def prefix():
    lines = [prediction(s, j) for s, j in product(range(32), range(8))]
    for g, j in product(range(16), range(8)):
        a, b = (lines[16*g+8*side+j].split() for side in (0, 1))
        require(a[-1] == b[-1], "changed service")
        if g < 8:
            require(tuple(int(a[k])-int(b[k]) for k in (4, 5)) ==
                    ((0, 0), (144, 96), (0, 0), (96, 64))[g//2], "wrong activity contrast")
    return ("\n".join(lines)+"\n").encode()


def times(data):
    lines = data.decode("ascii").splitlines()
    require(len(lines) == 768, "bad panel count")
    panels = defaultdict(list)
    for b, i in product(range(24), range(32)):
        tag, block, pos, group, side, wall, cpu = lines[32*b+i].split()
        g = ((2*b+3)*(i//2)+(b+1)//2) % 16
        k = (b+1+i+g) % 2
        require([tag, block, pos, group, side] == ["ns", *map(str, (b, i, g, k))], "wrong order")
        require(min(int(wall), int(cpu)) > 0, "bad duration")
        panels[g, k].append((int(wall), int(cpu)))
    require(len(panels) == 32 and all(len(v) == 24 for v in panels.values()), "incomplete comparison")
    return panels


def audit(data):
    require(data.startswith(prefix()), "wrong preflight")
    return times(data[len(prefix()):])


def replay():
    from handset import SECOND
    source_check()
    raw = (CAPTURE / "run.json").read_bytes()
    require(sha(raw) == SECOND["metadata"], "isolation metadata mismatch")
    run = json.loads(raw)
    data = (CAPTURE / "stdout.txt").read_bytes()
    require(sha(data) == run["capture"] and sha(prefix()) == run["prefix"] == SECOND["prefix"] and
            run["client"] == SECOND["client"] and run["sources"] == SECOND["sources"] == sources(),
            "isolation evidence mismatch")
    return audit(data)


def summarize(panels):
    lines = prefix().decode("ascii").splitlines()
    print("workload order visits copies wall_a wall_b delta min max wins_b ties even odd thread_delta thread_wins_b")
    for g in range(16):
        factor = 64 if g >= 12 else 1
        costs = [[sum(int(lines[16*g+side*8+j].split()[k]) for j in range(8))*factor
                  for side in (0, 1)] for k in (4, 5)]
        wall, cpu = [stats(panels, (g, 0), (g, 1), timer) for timer in (0, 1)]
        print(NAMES[g//2], g % 2, *costs, *wall, cpu[2], cpu[5])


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
