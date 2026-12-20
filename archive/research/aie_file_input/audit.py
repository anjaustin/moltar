"""Replay the Devonn red-team captures and kernel traces. Never contacts a device."""

import argparse
import io
import json
import lzma
import re
import statistics
from pathlib import Path

import devonn

TRACES = "f2355dfb50e65f0d1f4493f0a134b57ef9403e2bd5240e30bd23e509db8b0b4a"
REPLIES = "c9b440d5156a6ffd4b81f5f9ae852e2ac2ca996d1591f2a2b60353326860d12d"
CASES = ("base", "one-tap", "one-bit", "permute", "other-pairs", "zero-mix", "repeat")
IRQ = ("irq_handler_entry irq=120 name=aie", "irq_handler_exit irq=120 ret=handled")
# This is a test of nine particular traces, not a requirement that future jobs
# have identical scheduling, file descriptors or sync calls.
FRAME_EVENTS = [
    "sys_enter 29 4 c0104e09", "out D", *IRQ, "in", "sys_exit 29 0",
    "sys_enter 29 4 40204e05", "sys_exit 29 0",
    "sys_enter 29 4 c0104e0c", "sys_exit 29 0",
    "sys_enter 29 f 40086200", "sys_exit 29 0",
    "sys_enter 29 f 40086200", "sys_exit 29 0",
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def traces():
    """Retain integer microseconds, CPU, client PID (or - for IRQ) and event."""
    blocks = devonn.evidence("traces.txt", TRACES).decode().split("# ")
    require(blocks.pop(0) == "", "unexpected trace prefix")
    for block in blocks:
        header, *lines = block.splitlines()
        events = []
        for line in lines:
            clock, cpu, pid, message = line.split(" ", 3)
            require(re.fullmatch(r"\d+\.\d{6}", clock) and 0 <= int(cpu) < 8, "bad trace time or CPU")
            events.append((int(clock.replace(".", "")), int(cpu), pid, message))
        yield json.loads(header), events


def check_trace(meta, events, job):
    require(events and len(events) == meta["entries"] == meta["written"], "trace lost events")
    pid = events[0][2]
    require(pid.isdigit() and events[0][3] == "marker", "missing client marker")
    before, after = meta["outer_irq"]
    if job is None:
        require(after == before, "setup changed the AIE counter")
    else:
        require(pid == str(job["pid"]) and (before, after) == (job["irq_before"], job["irq_after"]),
                "trace and native client disagree")
    active, pending, last = True, False, 0
    commands, interrupts, window = [], [], []
    for i, (time, cpu, actor, message) in enumerate(events):
        require(time >= last, "trace clock went backwards")
        last = time
        if job and job["submitted_ns"] <= 1000*time <= job["done_ns"]:
            window.append((time, message))
        if message in IRQ:
            require(actor == "-", "interrupt attributed to a userspace PID")
            interrupts.append((cpu, message))
            continue
        require(actor == pid, "different client in trace")
        if message.startswith("out "):
            require(active, "client switched out twice")
            active = False
        elif message == "in":
            require(not active, "client switched in twice")
            active = True
        elif message.startswith("sys_enter 29 "):
            require(active and not pending, "unexpected ioctl entry")
            pending = True
            _, _, fd, cmd = message.split()
            if (int(cmd, 16) >> 8) & 255 == 0x4E:
                commands.append((fd, cmd))
        elif message == "sys_exit 29 0":
            require(active and pending, "unpaired ioctl exit")
            pending = False
        else:
            require(i == 0 and message == "marker", "unexpected event or failed ioctl")
    require(not active and not pending and events[-1][3] in ("out X", "out Z"), "incomplete trace")
    expected = ["4e00"] + (["c0104e09", "40204e05", "c0104e0c"] if job else [])
    require(commands == [("4", cmd) for cmd in expected], "wrong FDVT command sequence")
    require(interrupts == ([(0, msg) for msg in IRQ] if job else []), "missing or extra AIE interrupt")
    if job is None:
        return None
    require([msg for _, msg in window] == FRAME_EVENTS, "IRQ, sleep or ioctl outside its expected window")
    enter, off, irq, handled, resumed, leave = [t for t, _ in window[:6]]
    require(enter < off < irq < handled < resumed < leave, "incorrect interrupt timing")
    return {"enqueue_to_irq_us": irq - enter, "off_cpu_us": resumed - off}


def replay():
    plan = json.loads(devonn.evidence("predictions.json", devonn.PREDICTIONS))
    require(set(plan["cases"]) == set(CASES), "wrong prediction cases")
    stream = io.BytesIO(lzma.decompress(devonn.evidence("challenge.xz", REPLIES)))
    log = list(traces())
    require([meta["case"] for meta, _ in log] == ["before", *CASES, "after"], "missing or reordered runs")
    results, timings, requests = {}, {}, set()
    last_time, last_irq = 0, 591
    for meta, events in log:
        name = meta["case"]
        require(events and events[0][0] > last_time and meta["outer_irq"][0] == last_irq, "discontinuous series")
        last_time, last_irq = events[-1][0], meta["outer_irq"][1]
        header = stream.readline()
        if name not in CASES:
            require(header == b'{"setup":true,"released":true}\n', "bad setup response")
            response = header
            check_trace(meta, events, None)
        else:
            data = stream.read(1_717_200)
            response = header + data
            job, planes = devonn.unpack(response)
            require(job["request_id"] not in requests, "repeated request")
            requests.add(job["request_id"])
            timings[name] = check_trace(meta, events, job)
            prediction = plan["cases"][name]
            for key in ("packed_sha256", "native_kernel_sha256", "yuyv_sha256", "readback_sha256"):
                require(job[key] == prediction[key], f"{name}: {key} differs from prediction")
            for key in ("loop65", "loop66"):
                require(devonn.digest(planes[key]) == prediction[key+"_sha256"], f"{name}: wrong {key}")
            results[name] = data
        require(devonn.digest(response) == meta["capture_sha256"], f"{name}: changed native reply")
    require(not stream.read(1) and last_irq == 598, "unexpected end of series")
    return plan, results, timings


def arithmetic(plan, results, elf=None):
    import challenge

    require(devonn.digest((devonn.HERE / "devonn.c").read_bytes()) == challenge.SOURCE, "client source changed")
    require(plan["client_sha256"] == challenge.CLIENT, "wrong client binary in predictions")
    seed = int(plan["seed"])
    if elf:
        from verify_tables import emulate
        factory = emulate(elf)
        require(challenge.predictions(seed, factory) == devonn.evidence("predictions.json", devonn.PREDICTIONS),
                "full predictions differ from vendor reconstruction")
    vectors = challenge.cases(seed)
    for name, args in vectors.items():
        prediction = plan["cases"][name]
        frame, expected = challenge.predict(*args)
        patch = challenge.coefficients(*args[1:])
        for key, value in (("wire", challenge.wire(*args)), ("yuyv", frame), ("packed", patch)):
            require(challenge.sha(value) == prediction[key+"_sha256"], f"{name}: wrong {key}")
        require(results[name] == expected, f"{name}: unexpected pyramid or feature bytes")
        if elf:
            require(emulate(elf, yuyv=frame, patch=patch) == factory, "changed factory initialization")
    return {
        "relations": challenge.check_relations(results),
        "base_alternative_model_errors": challenge.alternatives(*vectors["base"], results["base"]),
        "mock_completion_controls": len(vectors) if elf else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arithmetic", action="store_true", help="also recompute all bytes (requires NumPy)")
    parser.add_argument("--elf", type=Path, help="also run mocked completion with the matched vendor library")
    args = parser.parse_args()
    plan, results, timings = replay()
    report = {
        "verified_against_predictions": sum(map(len, results.values())),
        "loop66_bytes": 172800 * len(results),
        "outer_irq": [591, 598], "setup_controls": 2, "timings": timings,
        "median_off_cpu_us": statistics.median(v["off_cpu_us"] for v in timings.values()),
    }
    if args.arithmetic or args.elf:
        report.update(arithmetic(plan, results, args.elf))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
