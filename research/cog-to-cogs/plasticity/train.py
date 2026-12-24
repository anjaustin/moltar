"""Seal the two training runs before allowing validation. Takes only a training tape."""
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream import HERE, FILES, digest, framing, load, save
from switches import compile_switches, training_sources

ARMS = {"feedback":1, "open":0}
OUTPUTS = ("model.bin", "observed.bin", "prior.bin", "commitments.bin", "stats.json")
BUILD = ("circuits.json", "switches.h", "fabric")


def check_tape(tape):
    data = load(tape/"prepared.json")
    assert data["inputs"]["train"] == FILES["train"][1] and data["inputs"]["sources"] == framing()
    assert data["vocab"] == digest(tape/"vocab.json") and data["train_bin"] == digest(tape/"train.bin")
    assert (tape/"train.bin").stat().st_size == 4*data["events"] < 2**32
    return data


def check_arm(folder, receipt):
    assert all(receipt["hashes"][name] == digest(folder/name) for name in OUTPUTS)


def verify(tape, out):
    frozen = load(out/"sealed.json")
    assert frozen["inputs"]["sources"] == training_sources()
    assert frozen["inputs"]["tape"] == check_tape(tape)
    assert all(frozen["build"][name] == digest(out/name) for name in BUILD)
    assert set(frozen["runs"]) == set(ARMS)
    for name in ARMS:
        check_arm(out/name, frozen["runs"][name])
    return frozen


def train(tape, out):
    data = check_tape(tape)
    out.mkdir(parents=True, exist_ok=False)
    flags = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
    inputs = dict(sources=training_sources(), tape=data, platform=platform.platform(),
                  compiler=subprocess.check_output(["clang++", "--version"], text=True), flags=flags)
    save(out/"inputs.json", inputs)
    compile_switches(out)
    subprocess.run(["clang++", *flags, "-I", out, HERE/"fabric.cpp", "-o", out/"fabric"], check=True)
    build = {name:digest(out/name) for name in BUILD}
    print("Locked circuits", build, flush=True)
    runs = {}
    # Keep the two sparse memories out of RAM at the same time. Each arm gets
    # its own blank process and reads only the original sequential training tape.
    for name, feedback in ARMS.items():
        folder = out/name
        folder.mkdir()
        start = perf_counter_ns()
        subprocess.run([out/"fabric", "train", tape/"train.bin", folder, str(feedback)], check=True)
        elapsed = perf_counter_ns()-start
        stats = load(folder/"stats.json")
        assert (stats["rows"], stats["events"], stats["feedback"]) == (data["rows"], data["events"], feedback)
        assert (folder/"commitments.bin").stat().st_size == 24*data["events"]
        for bank in ("observed", "prior", "bridge"):
            c = stats[bank]
            assert c["different"] == c["challenges"] + c["both_wrong"]
            assert c["protected"]-c["opened"] == c["locked"]
            assert c["deferred"] == c["opened"]
            if not feedback:
                assert c["protected"] == c["opened"] == 0
        sizes = {n:(folder/n).stat().st_size for n in OUTPUTS}
        runs[name] = dict(training_process_ns=elapsed, stats=stats, sizes=sizes,
                          hashes={n:digest(folder/n) for n in OUTPUTS})
        save(folder/"trained.json", runs[name])
        print(name, runs[name], flush=True)
    assert inputs["sources"] == training_sources() and check_tape(tape) == data
    save(out/"sealed.json", dict(inputs=inputs, build=build, runs=runs))
    verify(tape,out)
    print("Both frozen", digest(out/"sealed.json"), flush=True)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv)!=3:
        sys.exit("python -IB train.py TAPE_DIR NEW_TRAINING_DIR")
    train(*map(Path,sys.argv[1:]))
