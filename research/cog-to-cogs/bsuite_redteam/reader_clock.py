"""Separate offline timings for the locked STAGES.md questions, intact reader only.

Use all eight questions in both orders, 1,024 observations per order and
question. Keep every interval, including zeros and a back-to-back clock read.
For each observation sum the two extraction intervals and the two assignment
intervals separately. Report medians and counts of zero readings; subtract
nothing. No new inference. Stop if any result differs from the public reader.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent


def collect(out, raw_clock):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for lock in ("reader_clock.sha256", "stages.sha256"):
        for line in (HERE / lock).read_text().splitlines():
            digest, path = line.split("  ")
            assert sha256((HERE / path).read_bytes()).hexdigest() == digest, path
    out.mkdir()
    # Keep the public reader intact as the reference in the same executable.
    source = (HERE / "../../memory/facts.c").read_text()
    start = source.index("static int schedule(")
    stop = source.index("static enum fact_reason departure(", start)
    (out / "schedule.inc").write_text(source[start:stop])
    exe = out.resolve() / "clock"
    flags = ["-D_DARWIN_C_SOURCE", "-DREADER_CLOCK=CLOCK_MONOTONIC_RAW"] if raw_clock else []
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", *flags,
                    "-I", out, HERE / "reader_clock.c", "-o", exe], check=True)
    binary = sha256(exe.read_bytes()).hexdigest()
    (out / "binary.sha256").write_text(f"{binary}  clock\n")
    panel = HERE.parent / "verification"
    cases = [c for c in map(json.loads, (panel / "cases.jsonl").read_bytes().splitlines())
             if c["family"] == "labels"]
    assert [c["i"] for c in cases] == [0, 1, 8, 9, 16, 17, 24, 25]
    answers = map(json.loads, (panel / "answers.jsonl").read_bytes().splitlines())
    drafts = {a["i"]: a["draft"] for a in answers if a["platform"] == "host"}
    samples = []
    for step in (1, -1):
        for c in cases:
            raw = subprocess.check_output([exe, c["question"], *c["docs"][::step], drafts[c["i"]]])
            (out / f"{c['i']}-{'forward' if step == 1 else 'reverse'}.csv").write_bytes(raw)
            assert len(raw.splitlines()) == 1024
            for line in raw.splitlines():
                control, q, e1, a1, e2, a2, solve, compare = map(int, line.split(b","))
                samples.append((control, q, e1+e2, a1+a2, solve, compare))
    assert binary == sha256(exe.read_bytes()).hexdigest()
    fields = ("control", "question", "extract", "assign", "departure", "decision")
    return {key: dict(n=len(values), zero=values.count(0), median_ns=median(values))
            for key, values in zip(fields, zip(*samples))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for executable and per-call intervals")
    parser.add_argument("--raw", action="store_true", help="use CLOCK_MONOTONIC_RAW")
    args = parser.parse_args()
    print(json.dumps(collect(args.out, args.raw), indent=2))
