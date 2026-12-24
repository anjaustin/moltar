"""Train and seal the probability reader. No validation input is accepted."""
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
META = HERE.parent/"meta-plasticity"
DOC = META/"document"
RAILS = DOC/"rails"
sys.path[:0] = [str(HERE), str(RAILS)]
from draw import compile_draw
from records import scoring, digest, save, load, topic
from measure import document
from stream import sources, write

FILES = ("types.bin", "local.h", "court.h", "switches.h", "circuits.json", "draw.h",
         "gen", "routes.bin", "spelling.bin", "model.bin", "stats.json")
FLAGS = ("-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Werror")


def inputs(tape):
    src = document.lock(tape)
    src["sources"].update(sources([HERE/n for n in ("PLAN.md", "draw.py", "routing.h", "fabric.cpp", "fit.py")]
                                  + [RAILS/n for n in ("measure.py", "records.py")]))
    assert src["tape"]["separator"] == "20"
    return src


def codes(s):
    return [ord(c)+1 for c in s]


def compile_gen(out):
    switches = document.earlier.compile_fabric(out)
    switches["draw"] = compile_draw(out)
    subprocess.run(["clang++", *FLAGS, "-I", out, HERE/"fabric.cpp", "-o", out/"gen"], check=True)
    return switches


def block(f, stride):
    n, = struct.unpack("<Q", f.read(8))
    data = memoryview(f.read(n*stride*4)).cast("I")
    assert len(data) == n*stride
    return data


def compare_tree(run, old):
    with (run/"model.bin").open("rb") as new, old.open("rb") as prior:
        depth = new.read(4)
        assert depth == prior.read(4)
        cells, totals = block(new, 8), block(new, 1)
        assert cells == block(prior, 8) and totals == block(prior, 1)
        for stride in (4, 1, 4):
            block(prior, stride)
        edges, previous = block(new, 4), block(new, 1)
        assert edges == block(prior, 4) and previous == block(prior, 1) and not prior.read(1)
    return dict(depth=struct.unpack("<I", depth)[0], nodes=len(cells)//8-1, edges=len(edges)//4-1,
                events=len(previous)-1, baseline=digest(old))


def fit(tape, run):
    lock = inputs(tape)
    run.mkdir(parents=True, exist_ok=False)
    save(run/"inputs.json", lock)
    with (run/"types.bin").open("xb") as f:
        for s in load(tape/"vocab.json")[1:]:
            assert " " not in s
            write(f, [*codes(s), 0])
    circuits = compile_gen(run)
    print("Switch checks passed. Training from blank.", flush=True)
    subprocess.run([run/"gen", "train", run, tape/"train.bin"], check=True)
    stats = load(run/"stats.json")
    assert stats["types"] == lock["tape"]["vocabulary"]
    assert all(stats[k] == lock["tape"][k] for k in ("events", "rows"))
    assert inputs(tape) == lock
    build = dict(compiler=subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0],
                 flags=FLAGS, circuits=circuits)
    save(run/"sealed.json", dict(inputs=lock, build=build, stats=stats,
                                 files={name: digest(run/name) for name in FILES}))
    print(stats, "Sealed:", digest(run/"sealed.json"))


def verify(tape, run):
    seal = load(run/"sealed.json")
    assert inputs(tape) == seal["inputs"]
    assert all(digest(run/n) == seal["files"][n] for n in FILES)
    return seal


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB fit.py TRAIN_TAPE NEW_RUN")
    fit(*map(Path, sys.argv[1:]))
