"""Compile the document fabric, train every arm from blank, and seal them.

The seven earlier arms are rebuilt with challenges off. Their saved
records must equal the earlier sealed ones byte for byte.

    python -IB build.py TRAIN_TAPE NEW_RUN [EARLIER_RUN]
"""
from collections import Counter
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path[:0] = [str(HERE.parent.parent/"plasticity"), str(HERE.parent), str(HERE)]
from stream import digest, load, save, sources
from switches import training_sources
import build as earlier

HALF, PREFIX, OFF = 18359, 2000, 4  # Challenges off is one mask bit.
ARMS = {  # limit, skip, carried class scores, mask, mark
    "document": (0, 0, "-", 0, HALF),
    "document-class": (0, 0, "-", 2, HALF),
    "document-prefix": (PREFIX, 0, "-", 0, 0),
    "learned": (0, 0, "-", OFF, HALF),
    "pooled-only": (0, 0, "-", 2 | OFF, HALF),
    "blank": (0, 0, "-", 3 | OFF, HALF),
    "address-only": (0, 0, "-", 1 | OFF, HALF),
    "half": (HALF, 0, "-", OFF, 0),
    "second-blank": (0, HALF, "-", OFF, HALF),
    "second-carry": (0, HALF, "half", OFF, HALF),
}
EARLIER = ("learned", "pooled-only", "blank", "address-only", "half", "second-blank", "second-carry")
FILES = ("state.bin", "pooled.bin", "stats.json", "hashes.json", "answers.bin", "document.bin")
UNCHANGED = ("state.bin", "pooled.bin", "answers.bin")
HEADERS = ("switches.h", "local.h", "court.h", "fabric")
PAIRS = earlier.PAIRS + (("document", "learned"), ("document-class", "pooled-only"))


def lock(tape):
    parent = sources([PARENT/n for n in ("circuits.py", "fabric.cpp", "build.py")])
    return dict(sources=training_sources() | parent | sources([HERE/n for n in ("PLAN.md", "fabric.cpp", "build.py")]),
                tape=earlier.check_tape(tape))


def fit(tape, out, previous):
    before = lock(tape)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"inputs.json", before)
    sizes = earlier.compile_fabric(out)  # The earlier circuits and address tree, unchanged.
    checks = earlier.verify()
    flags = ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
    subprocess.run(["clang++", *flags, "-I", out, HERE/"fabric.cpp", "-o", out/"fabric"], check=True)
    build = {n: digest(out/n) for n in HEADERS}
    arms = {}
    for name, (limit, skip, carried, mask, mark) in ARMS.items():
        folder = out/name
        folder.mkdir()
        carried_path = str(out/carried/"pooled.bin") if carried != "-" else "-"
        start = perf_counter_ns()
        subprocess.run([out/"fabric", "train", tape/"train.bin", folder, str(limit), str(skip), carried_path, str(mask), str(mark)], check=True)
        stats = load(folder/"stats.json")
        arms[name] = dict(limit=limit, skip=skip, mask=mask, mark=mark, stats=stats, elapsed_ns=perf_counter_ns()-start,
                          hashes={n: digest(folder/n) for n in FILES})
        print(name, {k: v for k, v in stats.items() if k != "fabric"}, flush=True)
    assert lock(tape) == before
    same = load(out/"half/hashes.json")["final"] == load(out/"learned/hashes.json")["mark"]
    unchanged = None
    if previous is not None:
        seal = load(previous/"sealed.json")
        unchanged = {n: all(arms[n]["hashes"][f] == seal["arms"][n]["hashes"][f] for f in UNCHANGED) for n in EARLIER}
        assert all(unchanged.values()), unchanged
    paired = {}
    truth = memoryview((tape/"train.bin").read_bytes()).cast("I")
    first = arms["half"]["stats"]["events_first"]
    for a, b in PAIRS:
        left = memoryview((out/a/"answers.bin").read_bytes()).cast("I")
        right = memoryview((out/b/"answers.bin").read_bytes()).cast("I")
        if a == "learned" and b.startswith("second-"):
            left = left[first:]  # The continuation on the same rows.
        actual = truth[first:] if b.startswith("second-") else truth
        assert len(left) == len(right) == len(actual)
        c = Counter()
        for p, q, y in zip(left, right, actual):
            earlier.compare(c, p, q, y)
        paired[f"{a} versus {b}"] = dict(c)
        print(a, "versus", b, dict(c), flush=True)
    save(out/"sealed.json", dict(inputs=before, circuits=sizes, verification=checks, flags=flags,
                                 compiler=subprocess.check_output(["clang++", "--version"], text=True),
                                 platform=platform.platform(), build=build, half_equals_full_at_half=same,
                                 earlier_arms_unchanged=unchanged, paired=paired, arms=arms))
    print("Sealed", digest(out/"sealed.json"), "half equals full:", same, "earlier arms unchanged:", unchanged, flush=True)


def verify_seal(tape, out):
    seal = load(out/"sealed.json")
    assert seal["inputs"] == lock(tape)
    assert all(seal["build"][n] == digest(out/n) for n in HEADERS)
    for name, arm in seal["arms"].items():
        assert all(arm["hashes"][n] == digest(out/name/n) for n in FILES)
    return seal


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (3, 4):
        sys.exit("python -IB build.py TRAIN_TAPE NEW_RUN [EARLIER_RUN]")
    fit(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) == 4 else None)
