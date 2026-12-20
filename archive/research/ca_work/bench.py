"""Generate the C clock from the pinned circuits, build locally, or audit a capture.

This script has no handset execution path. All builds go to a new directory.
"""

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from circuit import (
    HERE,
    fixture,
    launch,
    lesson,
    oracle,
    reader,
    require,
    shifts,
    sweep,
    word,
)
from costs import episode, lesson_engine, query_engine

METHODS = ("events", "scan", "mask")
POLICIES = ("between", "late", "blank", "settled")
FLAGS = ("-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fno-ident")
MASK = (1 << 64)-1


def sha(data):
    return hashlib.sha256(data).hexdigest()


def order(backward):
    return tuple(word(v, backward) for v in fixture.DRIVES)


def render(backward=False):
    """Static drives and routing instructions. Contains no predicted answers."""
    def array(xs, f=str):
        return "{"+",".join(f(v) for v in xs)+"}"

    def plane(x):
        return f"P(0x{x >> 64:x}ULL,0x{x & MASK:x}ULL)"

    def wires(program):
        return array(sorted(program.links), array)

    lessons = order(backward)
    p = lesson(170, 0)
    slot, _ = reader(8)
    require((len(p.base), len(p.links), len(slot.base), len(slot.links)) == (34, 156, 11, 28), "clock")
    lines = [f"static const Plane {'EAST' if e else 'NORTH'+str(d)}={plane(m)};"
             for e, d, m in shifts(p.boards)]
    lines += [
        f"static const Plane RECORDS={plane(sum(1 << (5*j) for j in range(8)))};",
        f"static const Wire training_links[156]={wires(p)}, query_links[28]={wires(slot)};",
        f"static const Byte logical[4]={array(lessons)};",
    ]
    stimuli = [[7 if drive & (1 << j) else 0 for drive in lessons] for j in range(8)]
    lines.append("static const Byte stimuli[8][4]="+array(stimuli, array)+";")
    lower = (1 << fixture.SIZE)-1
    voter = []
    for code in range(8):
        triple = tuple((code >> i) & 1 for i in range(3))
        raw = fixture.fixture((triple,))[0]
        voter.append([x & ~lower for x in raw.base])
    lines.append("static const Plane votes[8][34]="+array(voter, lambda v: array(v, plane))+";")
    drives, queries = [], []
    for rev in (False, True):
        q = [launch(word(x, rev)) for x in range(256)]
        queries.append(array(q, plane))
        base = []
        for drive in lessons:
            lesson_word = word(drive, rev)
            settings = [v & lower for v in lesson(lesson_word, 0).base]
            for code in range(8):
                triple = tuple((code >> i) & 1 for i in range(3))
                actual = fixture.fixture((triple,), drives=(lesson_word,))[0]
                require(actual.links == p.links and actual.boards == p.boards and
                        actual.base == tuple(a | b for a, b in zip(settings, voter[code])), "input separation")
            base.append(array(settings, plane))
        drives.append(array(base))
    lines.append("static const Plane input[2][256]="+array(queries)+";")
    lines.append("static const Plane lesson_inputs[2][4][34]="+array(drives)+";")
    return ("\n".join(lines)+"\n").encode()


def build(folder, cc, sanitize=False, backward=False):
    folder.mkdir(exist_ok=False)
    header = render(backward)
    (folder / "schedule.h").write_bytes(header)
    client = folder / "bench"
    flags = [*FLAGS]
    if sanitize:
        flags.extend(("-fsanitize=address,undefined", "-fno-sanitize-recover=all"))
    subprocess.run([cc, *flags, "-I", str(folder), str(HERE / "bench.c"), "-o", str(client)], check=True)
    print("schedule", sha(header), "executable", sha(client.read_bytes()))


@lru_cache(maxsize=128)
def expected(policy, reverse, j, backward=False):
    """The checksum is a regression check on six 64-bit words per tick.

    Every response is also compared explicitly. No timing values are predicted.
    """
    checksum = 0

    def observe(trace):
        nonlocal checksum
        for step in trace:
            for v in step:
                checksum = ((checksum ^ (v & MASK))*1099511628211) & MASK
                checksum = ((checksum ^ (v >> 64))*1099511628211) & MASK

    pin = 1 << j
    if policy < 2:
        answers, totals, _ = episode(pin, reverse, policy == 1, observe=observe, drives=order(backward))
        hits = totals["teach_visits"]+totals["ask_visits"]
        copies = totals["teach_copies"]+totals["ask_copies"]
    else:
        state = 0
        if policy == 3:
            for d in order(backward):
                state = lesson_engine(word(d, reverse), int(bool(d & pin))).run(state)[-1].bits
        live = pin if policy == 3 else 255
        answers = bytes(oracle(live, x) for x in range(256))*4
        hits = copies = 0
        for _ in range(4):
            trace = query_engine(reverse).run(state)
            state = trace[-1].bits
            observe(trace)
            hits += sum(bin(t.active).count("1") for t in trace)  # noqa: FURB161
            copies += sum(trace[w.tick].active >> w.site & 1 for w in sweep(reverse)[0].links)
    return "".join(map(str, answers)), (f"{checksum:016x}", str(hits), str(copies))


def middle(xs):
    ordered = sorted(xs)
    return (ordered[11]+ordered[12])/2


def audit(data, backward=False):
    lines = iter(data.decode("ascii").splitlines())
    for policy in range(4):
        for j in range(8):
            require(next(lines) == f"answers {policy} {j} "+expected(policy, 0, j, backward)[0], "wrong responses")
        for rev, method, j in product(range(2), range(2), range(8)):
            out, fields = expected(policy, rev, j, backward)
            require(out == expected(policy, 0, j, backward)[0], "reference response mismatch")
            require(next(lines) == f"trace {policy} {rev} {method} {j} "+" ".join(fields), "trace mismatch")
    values = defaultdict(list)
    for b, i in product(range(24), repeat=2):
        tag, block, index, wall, cpu = next(lines).split()
        require((tag, int(block), int(index)) == ("ns", b, i) and min(int(wall), int(cpu)) > 0, "bad time")
        policy, method = divmod((i//2+(b+1)//2) % 12, 3)
        values[method, policy, (i+b+1) % 2].append((int(wall), int(cpu)))
    require(next(lines, None) is None, "extra data")
    return values


def summarize(values):
    for (m, policy) in product(range(3), range(4)):
        for timer, name in enumerate(("wall", "cpu")):
            a, b = ([v[timer] for v in values[m, policy, rev]] for rev in (0, 1))
            require(len(a) == len(b) == 24, "sample count")
            d = [x-y for x, y in zip(a, b)]
            print(METHODS[m], POLICIES[policy], name, "medians", middle(a), middle(b),
                  "paired saved median/range", middle(d), min(d), max(d), "wins", sum(x > 0 for x in d))
    for method, rev in product(range(3), range(2)):
        before, after = (values[method, k, rev] for k in (2, 3))
        print(METHODS[method], rev, "settled faster than blank (wall, CPU):",
              *(sum(a[t] > b[t] for a, b in zip(before, after)) for t in range(2)))


def replay(backward=False):
    folder = HERE / ("crossover" if backward else "moto")
    meta = json.loads((folder / "run.json").read_bytes())
    data = (folder / "stdout.txt").read_bytes()
    require(sha(data) == meta["capture"] and sha(render(backward)) == meta["header"] and
            sha((HERE / "bench.c").read_bytes()) == meta["source"] and
            list(FLAGS) == meta["flags"], "capture inputs changed")
    require(meta["uid"] == 2000 and max(meta["temp_tenths_c"]) < 400, "bad recorded conditions")
    return audit(data, backward)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="new directory")
    parser.add_argument("--cc", default="clang")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--backward", action="store_true", help="F0 CC AA 69 instead of AA CC F0 69")
    parser.add_argument("--read", type=Path, help="alternative raw stdout")
    args = parser.parse_args()
    if args.build:
        build(args.build, args.cc, args.sanitize, args.backward)
    else:
        summarize(audit(args.read.read_bytes(), args.backward) if args.read else replay(args.backward))
