"""Compile the read-only simulator and record the fixed interventions.

    python -IB measure.py TAPE DOCUMENT_RUN_ROOT NEW_DIRECTORY
"""
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
PLASTIC = DOC.parents[1]/"plasticity"
sys.path[:0] = [str(PLASTIC), str(DOC)]
from stream import digest, load, save, sources

# The document trainer itself imports the ancestor named build.
spec = importlib.util.spec_from_file_location("document_build", DOC/"build.py")
document = importlib.util.module_from_spec(spec)
spec.loader.exec_module(document)
scoring = document.earlier.scoring

PAIRS = {"document": "learned", "document-class": "pooled-only"}
MODES = ("local", "split", "late", "mixed", "snapshot", "echo")


def inputs(tape, base):
    run, ev = base/"run", base/"eval"
    seal = document.verify_seal(tape, run)
    previous = load(DOC/"results.json")
    validation = load(ev/"validation.json")
    assert validation["sealed"] == digest(run/"sealed.json")
    assert validation["reader"] == digest(DOC/"evaluate.py")
    assert digest(DOC/"topic.py") == load(DOC/"topic.json")["reader"]
    assert digest(DOC/"topic.json") == previous["topic"]
    for name, sha in validation["recordings"].items():
        assert digest(ev/name) == sha, name
    hashes = {k: v["hashes"] for k, v in seal["arms"].items()}
    for arm, control in PAIRS.items():
        for key in ("state.bin", "pooled.bin"):
            assert hashes[arm][key] == hashes[control][key]
        for n in (arm, control):
            assert validation["forced"]["scores"][n]["text"] == previous["validation_nonblank"][n]
            assert validation["free"][n]["status"] == previous["free_generation"][n]["status"]
    return dict(sealed=validation["sealed"], validation=digest(ev/"validation.json"),
                original=(validation["sealed"] == previous["sealed"] and
                          digest(ev/"validation.json") == previous["validation"]),
                tape=seal["inputs"]["tape"]["train_bin"], vocab=seal["inputs"]["tape"]["vocab"],
                sources=sources([HERE/n for n in ("rails.cpp", "measure.py", "PLAN.md")] +
                                [DOC/n for n in ("fabric.cpp", "topic.py", "results.json", "evaluate.py")] +
                                [PLASTIC/"evaluate.py"]),
                models={a: {k: hashes[a][k] for k in ("state.bin", "pooled.bin", "document.bin")}
                        for a in PAIRS})


def compile_reader(run, out):
    # Same source extraction as the preceding study. Omit its application
    # clock and main; retain the checkpoint loader and path without edits.
    prefix, cut, _ = (DOC/"fabric.cpp").read_text().partition("\nuint64_t hash_state(")
    assert cut and prefix.endswith("};\n")
    with (out/"document.h").open("x") as f:
        f.write(prefix + "\n} // namespace meta\n")
    flags = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
    subprocess.run(["clang++", *flags, "-I", run, "-I", out, HERE/"rails.cpp",
                    "-o", out/"rails"], check=True)
    return dict(compiler=subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0],
                flags=flags, header=digest(out/"document.h"), binary=digest(out/"rails"))


def match(ev, folder, arm, control):
    for name, mode in ((arm, "mixed"), (control, "local")):
        assert digest(folder/f"{mode}.bin") == digest(ev/f"{name}-free.bin"), (name, mode)
    observed = struct.iter_unpack("<II", (folder/"observed.bin").read_bytes())
    original = [struct.iter_unpack("<4I", (ev/f"{n}-forced.bin").read_bytes()) for n in (control, arm)]
    count = 0
    for pair, path, full in zip(observed, *original, strict=True):
        assert pair == (path[0], full[0]), (arm, count, pair, path[0], full[0])
        count += 1
    assert 4*count == (ev/"forced.bin").stat().st_size
    return count


def measure(tape, base, out):
    before = inputs(tape, base)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"inputs.json", before)
    build = compile_reader(base/"run", out)
    save(out/"build.json", build)
    ev = base/"eval"
    checks = {}
    # One sparse bank at a time. No process receives an evaluation score.
    for arm, control in PAIRS.items():
        folder = out/arm
        folder.mkdir()
        subprocess.run([out/"rails", base/"run"/arm, ev/"free.bin", folder, ev/"forced.bin"], check=True)
        checks[arm] = match(ev, folder, arm, control)
        print(arm, checks[arm], "observed pairs matched; mixed and local byte-identical", flush=True)
    assert inputs(tape, base) == before
    assert build["binary"] == digest(out/"rails")
    save(out/"recordings.json", dict(inputs=before, build=build, matched=checks,
         files={str(p.relative_to(out)): digest(p) for p in sorted(out.glob("*/*.bin"))}))
    print("Recordings:", digest(out/"recordings.json"))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB measure.py TAPE DOCUMENT_RUN_ROOT NEW_DIRECTORY")
    measure(*map(Path, sys.argv[1:]))
