"""Complete the original run with a cycle certificate and record the correction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import one
import record
from record import ABSENT, MEM, SEEDS, digest, handoffs, parts, save, scoring, send, write
from fit import load

FREE = ("corpus", "history", "handoff", "single", "single-handoff")
FORCED = ("corpus", "history", "single")


def batches(path):
    with path.open("rb") as f:
        while f.peek(1):
            steps = []
            while True:
                if f.peek(1)[0] == 4:
                    source, period, n = struct.unpack("<III", f.read(12))
                    assert source == 4 and 0 < period <= len(steps) and not n
                    yield steps, period
                    break
                step = record.read(f)
                steps.append(step)
                if step[-1] is None:
                    yield steps, 0
                    break


def inputs(tape, doc, rails, base):
    one.check(tape, base/"run", base/"one")
    return dict(parent=record.lock(tape, doc, rails, base/"run"), single=digest(base/"one/sealed.json"),
                recorder=digest(Path(__file__)))


def execute(base, out, arm, seed=None):
    single = arm.startswith("single")
    folder = base/("one" if single else "run")
    gen = base/"one/certified" if arm in ("history", "handoff") and seed else folder/"gen"
    policy = "corpus" if arm == "corpus" else "history"
    if seed:
        src = out/("handoff.bin" if arm.endswith("handoff") else "prompt.bin")
        dest = out/f"{arm}-{seed}.bin"
        subprocess.run([gen, "free", folder, src, dest, policy, str(seed)], check=True)
    else:
        subprocess.run([gen, "score", folder, out/"text.bin", out/f"{arm}-forced.bin",
                        policy, str(SEEDS[0])], check=True)


def observe(dataset, tape, doc, rails, base, out):
    before = inputs(tape, doc, rails, base)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"inputs.json", before)
    rows, p, words, _ = scoring.prepare(dataset, tape, out, b" ")
    for n in ("free.bin", "forced.bin"):
        assert digest(out/n) == digest(doc/"eval"/n)
    prompts = [parts(raw) for raw, _ in p.values()]
    answers = handoffs(doc, out/"free.bin", out/"mem.bin", prompts)
    with (rails/MEM/"split.bin").open("rb") as old:
        for answer in answers:
            status, _, units = scoring.free_response(old)
            assert answer == (units[0] if units else 0 if status == "end" else ABSENT)
        assert not old.read(1)
    for handoff, name in enumerate(("prompt", "handoff")):
        with (out/f"{name}.bin").open("xb") as f:
            for q, y in zip(prompts, answers, strict=True):
                write(f, (y if handoff else ABSENT,))
                send(f, q)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {(a, k): pool.submit(execute, base, out, a, k) for k in SEEDS for a in FREE}
        for (a, k), job in jobs.items():
            job.result()
            cycles = 0
            for answer, (seq, period) in zip(answers, batches(out/f"{a}-{k}.bin"), strict=True):
                cycles += bool(period)
                if a.endswith("handoff") and answer != ABSENT:
                    assert seq[0] == (3, 0, words[answer].decode() if answer else None)
                else:
                    assert seq[0][0] != 3
                assert all(step[0] != 3 for step in seq[1:])
            print(a, k, "certified cycles:", cycles, flush=True)
    with (out/"text.bin").open("xb") as f:
        for row in rows:
            send(f, parts(row))
    for a in FORCED:
        execute(base, out, a)
    assert before == inputs(tape, doc, rails, base)
    save(out/"recordings.json", dict(inputs=before, rows=len(rows), prompts=len(prompts), seeds=SEEDS,
                                    files={p.name: digest(p) for p in sorted(out.glob("*.bin"))}))
    print("Recorded", digest(out/"recordings.json"))


def check(base, out):
    data = load(out/"recordings.json")
    assert data["inputs"]["recorder"] == digest(Path(__file__))
    assert data["inputs"]["parent"]["gen"] == digest(base/"run/sealed.json")
    assert data["inputs"]["single"] == digest(base/"one/sealed.json")
    assert all(digest(out/n) == sha for n, sha in data["files"].items())
    return data


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 7:
        sys.exit("python -IB observe.py DATASET TAPE DOCUMENT_ROOT RAILS BASE NEW_EVAL")
    observe(*map(Path, sys.argv[1:]))
