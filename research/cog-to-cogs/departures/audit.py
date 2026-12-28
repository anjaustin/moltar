"""Supplementary check: compare prompts and sampled IDs, including the stop token."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from subprocess import check_output
import sys
from tempfile import TemporaryFile
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host


def observe(cmd, env, message, stream):
    with TemporaryFile() as log:
        start = perf_counter_ns()
        with host.server(cmd, env, stdout=log) as conn:
            startup = perf_counter_ns()-start
            timing = host.measure(conn, None, message, stream=stream)
        log.seek(0)
        trace = json.load(log)
    result = timing["reply"]
    assert result["finish_reason"] == "stop" and not result["stored"]
    assert result["prompt_tokens"] == len(trace["prompt"])
    assert bytes.fromhex(trace["draft"]).decode() == result["response"]
    assert 0 < trace["native_ns"] <= timing["complete_ns"]
    return dict(startup=startup, complete=timing["complete_ns"], native=trace["native_ns"],
                writes=trace["write_ns"], text=result["response"], basis=result.get("departure"),
                prompt=trace["prompt"], ids=trace["ids"])


def collect(data, observer, dest):
    rows = host.cases()
    assert host.manifest(rows) == json.loads((host.HERE/"freeze.jsonl").read_bytes())
    with host.models(data, host.MEMORY.parent/"colbert/moltar_rag_native") as (base, env):
        cmd = [observer, base/host.GEN, "--no-rag", "--no-memory"]
        with dest.open("x") as out:
            # One example of each basis, a deferral and an unrelated question.
            for i in (0, 24, 36, 72, 78, 87):
                for stream in (False, True):
                    before = observe(cmd+["--no-departure-recovery"], env, rows[i][0], stream)
                    after = observe(cmd, env, rows[i][0], stream)
                    for key in ("prompt", "ids"):
                        assert before[key] == after[key]
                        for run in (before, after):
                            run[key] = host.v.e.digest(run[key])
                    print(host.v.e.compact(dict(i=i, stream=stream, plain=before, default=after)), file=out)
            # Include launch, formatting and pipe I/O in this separate reader timing.
            payload = "".join(q+"\n" for q, _ in rows[:72])*1000
            start = perf_counter_ns()
            text = check_output([host.MEMORY/"test_departure", "--batch"], input=payload.encode())
            elapsed = perf_counter_ns()-start
            assert text.decode().splitlines() == [a for _, a in rows[:72]]*1000
            print(host.v.e.compact(dict(reader_ns=elapsed, requests=72000,
                                        observer=sha256(observer.read_bytes()).hexdigest())), file=out)


def report(path):
    if path == host.HERE/"trace.jsonl":
        assert sha256(path.read_bytes()).hexdigest() == "c2f21a41ad9d2917bff88e0c81efc56a7af397a8ccb3feb3f69b3a018fd1d0a1"
    *pairs, batch = map(json.loads, path.read_bytes().splitlines())
    _, *original = map(json.loads, (host.HERE/"host.jsonl").read_bytes().splitlines())
    assert [(p["i"], p["stream"]) for p in pairs] == [(i, s) for i in (0, 24, 36, 72, 78, 87)
                                                       for s in (False, True)]
    for p in pairs:
        for key in ("ids", "prompt"):
            assert p["plain"][key] == p["default"][key]
        for mode in ("plain", "default"):
            for key in ("text", "basis"):
                assert p[mode][key] == original[p["i"]][mode][key]
    print("PASS: 12 matching prompt and generation traces; reader batch ns/request",
          round(batch["reader_ns"]/batch["requests"]))
    for mode in ("plain", "default"):
        for stream in (False, True):
            runs = [p[mode] for p in pairs if p["stream"] == stream]
            print(mode, "stream" if stream else "json", "median startup / outside native (ms)",
                  round(median(r["startup"] for r in runs)/1e6, 3),
                  round(median(r["complete"]-r["native"]+r["writes"] for r in runs)/1e6, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=2, metavar=("DATA", "OBSERVER"), type=Path)
    parser.add_argument("records", nargs="?", type=Path, default=host.HERE/"trace.jsonl")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    if args.collect:
        collect(*args.collect, args.records)
    report(args.records)
