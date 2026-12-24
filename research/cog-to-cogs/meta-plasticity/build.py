"""Compile the circuits, train every arm from blank, and seal them before scoring.

    python -IB build.py TRAIN_TAPE NEW_RUN
"""
import importlib.util
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
from collections import Counter

HERE = Path(__file__).resolve().parent
PLASTIC = HERE.parent/"plasticity"
sys.path[:0] = [str(PLASTIC), str(HERE)]
from circuits import compile_header, verify
from stream import digest, load, save, sources
from switches import compile_switches, training_sources

# Another directory on the archived path also has train.py. Load this one by name.
_spec = importlib.util.spec_from_file_location("plastic_train", PLASTIC/"train.py")
plastic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plastic)
check_tape = plastic.check_tape

# The original paired comparison and scoring, by file path for the same reason.
_spec = importlib.util.spec_from_file_location("plastic_evaluate", PLASTIC/"evaluate.py")
scoring = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scoring)
compare, score = scoring.compare, scoring.score

HALF = 18359  # First of 36,718 training rows.
ARMS = {  # limit, skip, carried class scores, mask (1: no class scores, 2: no address scores), mark
    "learned": (0, 0, "-", 0, HALF),       # Address and class scores.
    "blank": (0, 0, "-", 3, HALF),         # Neither: every score stays at zero.
    "pooled-only": (0, 0, "-", 2, HALF),   # Class scores only.
    "address-only": (0, 0, "-", 1, HALF),  # Address scores only.
    "half": (HALF, 0, "-", 0, 0),
    "second-blank": (0, HALF, "-", 0, HALF),
    "second-carry": (0, HALF, "half", 0, HALF),
}
FILES = ("state.bin", "pooled.bin", "stats.json", "hashes.json", "answers.bin")
PAIRS = (("learned", "blank"), ("learned", "pooled-only"), ("pooled-only", "blank"),
         ("learned", "address-only"), ("address-only", "blank"),
         ("second-carry", "second-blank"), ("learned", "second-blank"))
HEADERS = ("switches.h", "local.h", "court.h", "fabric")


def lock(tape):
    mine = sources([HERE/n for n in ("PLAN.md", "circuits.py", "fabric.cpp", "build.py")])
    return dict(sources=training_sources() | mine, tape=check_tape(tape))


def compile_fabric(out):
    compile_switches(out)
    nine = load(out/"circuits.json")["sizes"]
    # The address tree, its counts and compiled primitives, without the earlier
    # clocks. Count visits on the same write, including redistributed evidence.
    body, sep, _ = (PLASTIC/"fabric.cpp").read_text().partition("\nvoid infer(")
    assert sep
    line = "    void count(Word id, Word y, Word time) {"
    assert body.count(line) == 1
    body = body.replace(line, "    vector<Word> totals{0};\n"+line+"""
        if (totals.size()<=id) totals.resize(id+1);
        totals[id]=increment(totals[id]);""")
    with (out/"local.h").open("x") as f:
        f.write(body)
    return dict(nine_switch=nine, court=compile_header(out))


def fit(tape, out):
    before = lock(tape)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"inputs.json", before)
    sizes = compile_fabric(out)
    checks = verify()
    flags = ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
    subprocess.run(["clang++", *flags, "-I", out, HERE/"fabric.cpp", "-o", out/"fabric"], check=True)
    build = {n: digest(out/n) for n in HEADERS}
    arms = {}
    for name, (limit, skip, carried, mask, mark) in ARMS.items():
        folder = out/name
        folder.mkdir()
        carried_path = str(out/carried/"pooled.bin") if carried != "-" else "-"
        args = [str(limit), str(skip), carried_path, str(mask), str(mark)]
        start = perf_counter_ns()
        subprocess.run([out/"fabric", "train", tape/"train.bin", folder, *args], check=True)
        stats = load(folder/"stats.json")
        first = arms["half"]["stats"]["events_first"] if "half" in arms else None
        if not limit and not skip:
            assert stats["events_first"]+stats["events_second"] == before["tape"]["events"]
            if first is not None:
                assert stats["events_first"] == first
        if skip:
            assert stats["events_first"] == 0
            assert stats["events_second"] == before["tape"]["events"]-first
        arms[name] = dict(limit=limit, skip=skip, mask=mask, mark=mark, stats=stats,
                          elapsed_ns=perf_counter_ns()-start, hashes={n: digest(folder/n) for n in FILES})
        print(name, {k: v for k, v in stats.items() if k != "fabric"}, flush=True)
    assert lock(tape) == before
    same = load(out/"half/hashes.json")["final"] == load(out/"learned/hashes.json")["mark"]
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
            compare(c, p, q, y)
        paired[f"{a} versus {b}"] = dict(c)
        print(a, "versus", b, dict(c), flush=True)
    seal = dict(inputs=before, circuits=sizes, verification=checks, flags=flags,
                compiler=subprocess.check_output(["clang++", "--version"], text=True),
                platform=platform.platform(), build=build, half_equals_full_at_half=same,
                paired=paired, arms=arms)
    save(out/"sealed.json", seal)
    print("Sealed", digest(out/"sealed.json"), "half equals full:", same, flush=True)


def verify_seal(tape, out):
    seal = load(out/"sealed.json")
    assert seal["inputs"] == lock(tape)
    assert all(seal["build"][n] == digest(out/n) for n in HEADERS)
    for name, arm in seal["arms"].items():
        assert all(arm["hashes"][n] == digest(out/name/n) for n in FILES)
    return seal


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB build.py TRAIN_TAPE NEW_RUN")
    fit(*map(Path, sys.argv[1:]))
