"""Build and verify one bounded OpenCL dispatch. No device operations here."""

import argparse
import json
import lzma
import struct
import subprocess
from collections import Counter
from itertools import product
from pathlib import Path

import identify
from learn import controller, learn, lessons, readout, record, simulate
from native import DATA, HERE, devonn, require, serialized, sha
from reconsider import LINKS, H, M, W
from test_prior import PAIRS, word

LIB = "7b35a7dab9947814b76c7f83797292067f8b4393c432df21383c8b789478c4f6"
PLAN = "d5adc72ed318a8214739ceb989fdf298bc1630bcd6c038c3644a708dee5fbf22"
PARITY_PLAN = "1cdf72cf189d0c304195be79c037006d7501aba9f8a54ed7fd3e04e8406e621a"
SENTINEL = 0xa5a5a5a5
MODES = ("live", "no-return", "no-error", "witness", "withhold", "basis", "reverse", "online")


def build(cc, dest):
    kernel = (HERE / "feedback.cl").read_text()
    dest.mkdir(exist_ok=True)
    with (dest / "feedback_source.h").open("x") as out:
        out.write("static const char kernel_source[] = "+json.dumps(kernel)+";\n")
    subprocess.run([cc, "-std=gnu11", "-O2", "-Wall", "-Wextra", "-Werror", "-fstack-protector-strong",
                    "-I", dest, HERE / "feedback.c", "-ldl", "-o", dest / "feedback"], check=True)


def encode(program):
    """Compile fixed masks and copy addresses. No states or answers in the input."""
    masks = [0]*4
    for shift, grid in program.starts():
        require(shift+grid.size <= 32, "too many sites")
        east, north = grid.edges
        masks[0] |= east << shift
        masks[{1: 1, 2: 2, 6: 3}[grid.width]] |= north << shift
    rows = [[] for _ in program.base]
    for t, i, u, j in program.links:
        rows[u].append((t << 10) | (i << 5) | j)
    words = [len(rows), *masks]
    for drive, links in zip(program.base, rows):
        words.extend((drive, len(links), *links))
    require(len(rows) <= 320 and len(words) <= 1024, "program too long")
    return struct.pack("<1024I", *words, *([0]*(1024-len(words))))


def cases():
    # Every raw four-pair history, then a fixed six-check test including
    # further observations after a possible first repair.
    for mode in MODES[:3]:
        links = [l for l in LINKS if not ((mode == "no-return" and l.board == M)
                 or (mode == "no-error" and l.board == H and l.target == W))]
        for prefix in product(PAIRS, repeat=4):
            history = (*prefix, (1, 1), (1, 1), (0, 0))
            yield mode, history, None, controller(history, links)
    for mode in MODES[3:]:
        for target, query in product(range(16), repeat=2):
            if mode == "witness":
                history = lessons(target, query)
            elif mode == "withhold":
                history = tuple((x, None) for x, _ in lessons(target, query))
            else:
                # All targets see the same raw examples. Only the labels vary.
                inputs = (1, 2, 4, 8)
                if mode == "reverse":
                    inputs = inputs[::-1]
                if mode == "online":
                    inputs = tuple((query+7*k) % 16 for k in range(16))
                history = (*((x, int(bool(x & target))) for x in inputs), (query, None))
            yield mode, history, target, learn(4, history)


def score_controller(stats, history, trace):
    q = p = last = history[0][0] & history[0][1]
    m = 0
    for i, (a, b) in enumerate(history[1:]):
        t = 96+35*i
        e = a & b
        new = e if last == e else p
        m = (m-(p ^ new)) % 4
        signal = (trace[t+12].active >> 5) & 1
        bits = trace[t+34].bits
        stats["checks"] += 1
        stats["repairs"] += signal
        stats["wrong_decisions"] += signal != p ^ new
        stats["wrong_working"] += ((bits >> 2) & 1) != new
        stats["wrong_core"] += (bits >> 6) != word(q, m)
        stats["wrong_issued"] += ((trace[t+1].active >> 3) & 1) != p
        require((trace[t+5].active >> 1) & 1 == e, "biased sensor")
        for k, step in enumerate(trace[t:t+35]):
            if k < 13 or not signal:
                require(not step.active >> 6, "changed protected switch")
                stats["locked_ticks"] += 1
        p, last = new, e


def score_learner(stats, history, target, trace):
    answers = readout(4, len(history), trace)
    mask = 15
    for (x, y), prediction in zip(history, answers):
        require(prediction == int(bool(x & mask)), "not the pre-update prediction")
        if y is not None:
            stats["online_mistakes"] += prediction != y
        if y == 0:
            mask &= ~x
    old = 0
    for step in trace:
        new = record(4, step.bits)
        require(not old & ~new, "reactivated cold record")
        old = new
    require(old == 15 ^ mask, "bad mask")
    query = history[-1][0]
    unseen = query not in {x for x, _ in history[:-1]}
    wrong = answers[-1] != int(bool(query & target))
    stats["queries"] += 1
    stats["wrong"] += wrong
    stats["unseen"] += unseen
    stats["wrong_unseen"] += wrong and unseen


def parity_cases():
    for cut, target, history, compiled in identify.trials():
        yield "cut" if cut else "intact", history, target, compiled


def batch(parity=False):
    count = 2048
    programs = bytearray(struct.pack("<I", count))
    expected = bytearray()
    totals = Counter()
    scores = {mode: Counter() for mode in (("intact", "cut") if parity else MODES)}
    for mode, history, target, item in (parity_cases() if parity else cases()):
        program = item[0] if parity else item
        programs.extend(encode(program))
        trace = simulate(program)
        words = [v for row in trace for v in row]
        expected.extend(struct.pack("<960I", *words, *([SENTINEL]*(960-len(words)))))
        totals["ticks"] += len(trace)
        totals["copies"] += len(program.links)
        if parity:
            identify.score(mode == "cut", target, history, item, trace, scores[mode])
        elif target is None:
            score_controller(scores[mode], history, trace)
        else:
            score_learner(scores[mode], history, target, trace)
    require(len(programs) == 4+4096*count, "wrong lane count")
    return bytes(programs), bytes(expected), {"lanes": count, **totals, "scores": scores}


def plan(client, parity=False):
    inputs, result, stats = batch(parity)
    return {"source": sha((HERE / "feedback.c").read_bytes()), "kernel": sha((HERE / "feedback.cl").read_bytes()),
            "client": sha(client.read_bytes()), "library": LIB, "input": sha(inputs), "trace": sha(result),
            **stats}


def verify(response, frozen, parity=False):
    inputs, expected, stats = batch(parity)
    require(frozen["input"] == sha(inputs) and frozen["library"] == LIB, "different GPU inputs")
    require(frozen["source"] == sha((HERE / "feedback.c").read_bytes())
            and frozen["kernel"] == sha((HERE / "feedback.cl").read_bytes()), "GPU sources changed")
    require(all(frozen[k] == v for k, v in stats.items()), "changed expected scores")
    header, data = response.split(b"\n", 1)
    report = json.loads(header)
    require(report["type"] == 4 and report["lanes"] == stats["lanes"] and report["command"] == 0x11f0
            and report["status"] == 0 and ("PowerVR" in report["device"] or "Imagination" in report["vendor"]),
            "not a completed GPU kernel")
    queued, submitted, start, end = report["event_ns"]
    begin, waited, read = report["host_ns"]
    require(0 < queued <= submitted <= start < end and 0 < begin < waited < read, "invalid timing")
    require(sha(data) == frozen["trace"] and data == expected, "wrong device trace")
    print(report)
    print(json.dumps(stats, indent=2))
    print("Native response:", sha(response))


def check_trace(trace, response, digest):
    """PowerVR interrupts are shared. Check ordering, without attributing every IRQ."""
    require(trace["plan"] == digest and trace["capture"] == sha(response) and trace["build"] == devonn.BUILD,
            "wrong GPU trace")
    report = json.loads(response.partition(b"\n")[0])
    start, waited, end = [ns//1000 for ns in report["host_ns"]]
    require(trace["written"] >= len(trace["events"]) and trace["pid"] > 0, "invalid GPU trace")
    last = start
    irq = sleeping = None
    calls = wakes = pairs = 0
    ioctl = False
    for t, cpu, msg in trace["events"]:
        require(last <= t <= end and 0 <= cpu < 8, "GPU trace outside client interval")
        last = t
        if msg == "irq_handler_entry irq=94 name=pvrsrvkm":
            require(irq is None, "duplicate IRQ")
            irq = cpu
        elif msg == "irq_handler_exit irq=94 ret=handled":
            require(irq == cpu, "unmatched IRQ")
            pairs += 1
            irq = None
        elif msg.startswith("out "):
            require(sleeping is None, "duplicate deschedule")
            sleeping = t
        elif msg == "in":
            require(sleeping is not None, "unexpected wake")
            wakes += t <= waited
            sleeping = None
        elif msg.startswith("ioctl "):
            require(not ioctl and sleeping is None, "misordered ioctl")
            calls += t <= waited
            ioctl = True
        else:
            require(msg == "result 0" and ioctl and sleeping is None, "bad driver return")
            ioctl = False
    require(irq is None and not ioctl and sleeping is None and calls and wakes and pairs, "missing GPU events")
    print("GPU trace:", len(trace["events"]), "events,", calls, "ioctls before wait returned,", pairs,
          "shared IRQ pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="NDK arm64 API 34 compiler")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--parity", action="store_true", help="the raw-input parity experiment")
    args = parser.parse_args()
    dest = args.directory or (DATA / "parity" if args.parity else DATA)
    if args.build:
        build(args.build, dest)
        frozen = plan(dest / "feedback", args.parity)
        with (dest / "gpu.json").open("xb") as out:
            out.write(serialized(frozen))
        print(sha(serialized(frozen)), frozen)
    else:
        frozen = (dest / "gpu.json").read_bytes()
        require(sha(frozen) == (PARITY_PLAN if args.parity else PLAN), "unrecognized prediction set")
        response = lzma.decompress((dest / "gpu.xz").read_bytes())
        verify(response, json.loads(frozen), args.parity)
        if (dest / "gpu-confirm.xz").exists():
            repeat = lzma.decompress((dest / "gpu-confirm.xz").read_bytes())
            require(response.partition(b"\n")[2] == repeat.partition(b"\n")[2], "different GPU outputs")
            verify(repeat, json.loads(frozen), args.parity)
            response = repeat
        check_trace(json.loads((dest / "gpu-trace.json").read_bytes()), response, sha(frozen))


if __name__ == "__main__":
    main()
