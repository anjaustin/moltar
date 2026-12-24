"""Train the set circuit from blank, seal it, then record with frozen GEN/MEM."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
GEN = HERE.parent/"probability"
sys.path.insert(0, str(GEN))
from fit import FLAGS, digest, load, save, scoring, sources
from observe import SEEDS, check, inputs
from record import parts
from one import check as check_parent

ARMS = ("fixed", "growing")
FILES = ("ordered.h", "sets", "stats.json", "commits.bin", "sets.bin")


def parent(b):
    return b/"wikitext2-probability"


def tape(b):
    return b/"wikitext2-consequences/tape"


def lock(b):
    g = parent(b)
    check_parent(tape(b), g/"run", g/"one")
    return dict(train=digest(tape(b)/"train.bin"), ordered=digest(g/"one/sealed.json"),
                sources=sources([HERE/name for name in ("PLAN.md", "sets.cpp", "run.py")]))


def compile_reader(g, dest, sanitize=False):
    header, marker, _ = (g/"one/single.cpp").read_text().partition("\nint main(")
    assert marker and header.endswith("} // namespace gen\n")
    with (dest/"ordered.h").open("x") as f:
        f.write(header)
    flags = (*FLAGS, *(("-O1", "-g", "-fsanitize=address,undefined",
                       "-fno-sanitize-recover=all") if sanitize else ()))
    subprocess.run(["clang++", *flags, "-I", dest, "-I", g/"one", "-I", g/"run",
                    HERE/"sets.cpp", "-o", dest/"sets"], check=True)
    return dict(compiler=subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0],
                flags=flags)


def learn(b, dest):
    before = lock(b)
    dest.mkdir(parents=True, exist_ok=False)
    build = compile_reader(parent(b), dest)
    subprocess.run([dest/"sets", "learn", tape(b)/"train.bin", dest], check=True)
    stats = load(dest/"stats.json")
    training = load(tape(b)/"prepared.json")
    assert all(stats[k] == training[k] for k in ("rows", "events"))
    assert (dest/"commits.bin").stat().st_size == stats["events"]*40
    assert before == lock(b)
    save(dest/"sealed.json", dict(inputs=before, build=build, stats=stats,
                                  files={name: digest(dest/name) for name in FILES}))
    print(stats, digest(dest/"sealed.json"))


def verify(b, dest):
    seal = load(dest/"sealed.json")
    assert seal["inputs"] == lock(b)
    assert all(seal["files"][name] == digest(dest/name) for name in FILES)
    return seal


def evaluate(b, run, src, out, arm, seed, scoring_mode=False, binary=None):
    subprocess.run([binary or run/"sets", "score" if scoring_mode else "free", src, parent(b)/"one",
                    run/"sets.bin", out, out.with_suffix(".trace"), arm, str(seed)], check=True)


def recording_inputs(b, dest):
    g = parent(b)
    verify(b, dest)
    recorded = check(g, g/"confirmed")
    expected = load(GEN/"results.json")
    assert recorded["inputs"] == expected["inputs"] == inputs(
        tape(b), b/"wikitext2-document", b/"wikitext2-rails", g)
    assert expected["recordings"] == digest(g/"confirmed/recordings.json")
    return dict(parent=digest(GEN/"results.json"), recordings=expected["recordings"],
                model=digest(dest/"sealed.json"))


def record(b, dest):
    before = recording_inputs(b, dest)
    src, out = parent(b)/"confirmed", dest/"eval"
    # The fixed intervention freezes its row scores at the original cut.
    rows = scoring.records(b/"wikitext2/dataset", "validation")
    cuts = [len(parts(r[:m[7].end()])) for r in rows if len(m := list(re.finditer(rb"\S+", r))) > 8]
    assert len(cuts) == load(src/"recordings.json")["prompts"] and set(cuts) == {9}
    out.mkdir(exist_ok=False)
    jobs = {}
    for a in ("off", *ARMS):
        jobs[f"{a}-forced"] = (src/"text.bin", a, SEEDS[0], True)
        for suffix, name in (("", "prompt"), ("-handoff", "handoff")):
            for seed in SEEDS:
                jobs[f"{a}{suffix}-{seed}"] = (src/f"{name}.bin", a, seed, False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = {name: pool.submit(evaluate, b, dest, path, out/f"{name}.bin", a, seed, forced)
                   for name, (path, a, seed, forced) in jobs.items()}
        for name, job in running.items():
            job.result()
            if name.startswith("off-"):
                assert digest(out/f"{name}.bin") == digest(src/f"single-{name[4:]}.bin")
    assert before == recording_inputs(b, dest)
    files = {f.name: digest(f) for f in sorted(out.iterdir())}
    save(out/"recordings.json", dict(inputs=before, files=files, disabled_matches=1+2*len(SEEDS)))
    print(len(files), "recorded files", digest(out/"recordings.json"))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4 or sys.argv[1] not in ("learn", "record"):
        sys.exit("python -IB run.py learn|record BUILD_ROOT RUN")
    (learn if sys.argv[1] == "learn" else record)(*map(Path, sys.argv[2:]))
