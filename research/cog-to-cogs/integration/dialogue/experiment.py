"""Freeze, generate without answers, then observe the external reference stream."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import HERE, build, recordings
from record import SEEDS

digest, save, load = build.digest, build.save, build.load
RULES = ("original", "half", "reverse", "forward")
HISTORIES = ("full", "questions", "reset", "bare")
COQA = (*RULES, *HISTORIES[1:])
WIKI = ("prompt", "handoff")
PRIOR = "893a4f9a251c6f7ba7fbc1ed58d0a0e35cedaf4fcda2a452fbce0c2837c8bc7f"


def files(path):
    return {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}


def check_inputs(b, out):
    build.check(b, out)
    a = load(out/"audit.json")
    assert a["training"] == digest(out/"training.json") and a["audit"] == digest(HERE/"audit.py")
    assert recordings(b, b/"wikitext2-sets") == PRIOR
    names = ("audit.py", "experiment.py", "respond.cpp", "metrics.py")
    return dict(training=a["training"], audit=digest(out/"audit.json"), prior=PRIOR,
                sources=build.sources([HERE/n for n in names]), validation=build.FILES["validation"][1],
                seeds=list(SEEDS), rules=list(RULES), histories=list(HISTORIES))


def freeze(b, out):
    lock = check_inputs(b, out)
    exe = build.compile_cpp(b, out, "respond")
    assert lock == check_inputs(b, out)
    compiler = subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0]
    save(out/"frozen.json", dict(inputs=lock, reader=digest(exe), compiler=compiler,
                                 flags=build.FLAGS, python=sys.version))
    print("Frozen:", digest(out/"frozen.json"))


def frozen(b, out):
    lock = load(out/"frozen.json")
    assert lock["inputs"] == check_inputs(b, out)
    assert lock["reader"] == digest(out/"respond")
    return digest(out/"frozen.json")


def invoke(b, out, task, src, dest, seed=None, mode="full", exe=None):
    coqa = task == "coqa"
    gen = out/"coqa" if coqa else build.parent(b)/"one"
    sets = (out/"coqa" if coqa else b/"wikitext2-sets")/"sets.bin"
    subprocess.run([exe or out/"respond", "free" if seed else "score", task,
                    gen, sets, out/task, src, dest, str(seed) if seed else mode], check=True)


def free(b, out):
    lock = frozen(b, out)
    dest = out/"free"
    dest.mkdir()
    # No answer column is decoded. Native inference sees only questions and stories.
    data = build.dataset(b, "validation", answers=False)
    build.present(dest/"questions.bin", data, False)
    n = sum(len(row["questions"]) for row in data)
    off = load(b/"wikitext2-sets/eval/recordings.json")["files"]

    def job(name, seed):
        d = dest/f"{name}-{seed}"
        d.mkdir()
        coqa = name == "coqa"
        src = dest/"questions.bin" if coqa else build.parent(b)/"confirmed"/f"{name}.bin"
        invoke(b, out, "coqa" if coqa else "wiki", src, d, seed=seed)
        for arm in COQA if coqa else RULES:
            assert (d/f"{arm}.trace").stat().st_size == 16*(n if coqa else 1893)
        if not coqa:
            tag = "-handoff" if name == "handoff" else ""
            assert digest(d/"original.bin") == off[f"growing{tag}-{seed}.bin"]
        print(name, seed, "complete", flush=True)

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(job, name, k) for k in SEEDS for name in ("coqa", *WIKI)]
        for item in jobs:
            item.result()
    assert lock == frozen(b, out)
    save(out/"responses.json", dict(frozen=lock, conversations=len(data), turns=n,
                                    matched_controls=2*len(SEEDS), files=files(dest)))
    print("Sealed free responses:", n, "questions,", digest(out/"responses.json"))


def committed(b, out):
    lock = load(out/"responses.json")
    assert lock["frozen"] == frozen(b, out) and lock["files"] == files(out/"free")
    return digest(out/"responses.json")


def observe(b, out):
    lock = committed(b, out)
    dest = out/"observed"
    dest.mkdir()
    data = build.dataset(b, "validation")
    build.present(dest/"external.bin", data, True)

    def job(name):
        if name == "wiki":
            invoke(b, out, "wiki", build.parent(b)/"confirmed/text.bin", dest, mode="wiki")
            assert digest(dest/"wiki.control") == digest(b/"wikitext2-sets/eval/growing-forced.bin")
        else:
            invoke(b, out, "coqa", dest/"external.bin", dest, mode=name)
        print("Observed", name, flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(job, ("wiki", *HISTORIES)))
    assert lock == committed(b, out)
    save(out/"observations.json", dict(responses=lock, files=files(dest)))
    print("Sealed observations:", digest(out/"observations.json"))


def recorded(b, out):
    lock = load(out/"observations.json")
    assert lock["responses"] == committed(b, out) and lock["files"] == files(out/"observed")
    return digest(out/"observations.json")


if __name__ == "__main__":
    jobs = {"freeze": freeze, "free": free, "observe": observe}
    if not __debug__ or len(sys.argv) != 4 or sys.argv[1] not in jobs:
        sys.exit("python -IB experiment.py freeze|free|observe BUILD_ROOT RUN")
    jobs[sys.argv[1]](*map(Path, sys.argv[2:]))
