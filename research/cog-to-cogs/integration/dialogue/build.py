"""Train a fresh dialogue reader and connect the frozen WikiText control."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SETS = HERE.parents[1]/"sets"
sys.path.insert(0, str(SETS))
from run import FLAGS, digest, load, parent, save, sources, tape, verify
from record import send, write
from stream import ROOT

REV = "0d9e9952f1ef6e5415492d3d84b5873259137e3c"
FILES = {"train": (7199, "4272ee344ef27112c50237a1ae3b1c90e65e11a101d6874b2f57e4c08d147135"),
         "validation": (500, "d66f4811dd137818923a3db7a629ce3cf9e73977b5e2541471311c1566bf349f")}
PLAN = "9f2660bc89d9129c5cdfa4b366cea05a497f636c0bcf49cba1740be4cb4776e1"
CASES = "5f6be7b0e2f72bef6309d8bf2241e9a33c2615de26b81e94436268c2fd9b5336"
CONTROL = "3311d5310f33dc37e7159e0dc2bb8c871af8fb49d2f413d7eff45f0b5434373a"


def dataset(b, split, answers=True):
    import pyarrow.parquet as pq
    from hashlib import sha256
    n, expected = FILES[split]
    path = b/"coqa"/f"{split}-00000-of-00001.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/stanfordnlp/coqa/resolve/{REV}/data/{path.name}"
        with urlopen(url, timeout=120) as response:
            data = response.read()
        assert sha256(data).hexdigest() == expected
        with path.open("xb") as f:
            f.write(data)
    assert digest(path) == expected
    cols = ["source", "story", "questions"] + (["answers"] if answers else [])
    records = pq.read_table(path, columns=cols).to_pylist()
    assert len(records) == n
    return records


def tokens(s):
    return re.findall(r"\w+|[^\w\s]", s.lower())


def present(path, records, answers):
    with path.open("xb") as f:
        for row in records:
            send(f, tokens(row["story"]))
            if answers:
                assert len(row["answers"]["input_text"]) == len(row["questions"])
            else:
                assert "answers" not in row
            for i, q in enumerate(row["questions"]):
                write(f, [1])
                send(f, tokens(q))
                if answers:
                    send(f, tokens(row["answers"]["input_text"][i]))
            write(f, [0])


def check_parent(b):
    s = b/"wikitext2-sets"
    assert digest(HERE/"PLAN.md") == PLAN and digest(s/"sealed.json") == CONTROL
    verify(b, s)
    wiring = load(s/"logic/verification.json")
    assert wiring["model"] == CONTROL
    for f in ("wired.cpp", "cells.h"):
        assert wiring["files"][f] == digest(s/"logic"/f)
    assert all(digest(ROOT/n) == h for n, h in wiring["sources"].items())
    return dict(model=CONTROL, plan=PLAN, revision=REV, train=FILES["train"][1],
                wired=digest(s/"logic/wired.cpp"), cells=digest(s/"logic/cells.h"),
                sources=sources([HERE/n for n in ("build.py", "paths.h", "train.cpp")]))


def compile_cpp(b, out, role, sanitize=False):
    s, g = b/"wikitext2-sets", parent(b)
    opts = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"] if sanitize else []
    dest = out/(role+("-checked" if sanitize else ""))
    assert not dest.exists()
    subprocess.run(["clang++", *FLAGS, *opts, "-I", out, "-I", s, "-I", s/"logic", "-I", SETS,
                    "-I", g/"one", "-I", g/"run", HERE/(role+".cpp"), "-o", dest], check=True)
    return dest


def train(b, out):
    before = check_parent(b)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"inputs.json", before)
    s = b/"wikitext2-sets"
    head, marker, _ = (s/"logic/wired.cpp").read_text().partition("\nint main(")
    assert marker and head.endswith("} // namespace sets\n")
    (out/"sealed.h").write_text(head)
    exe = compile_cpp(b, out, "train")
    wiki, coqa = out/"wiki", out/"coqa"
    wiki.mkdir()
    coqa.mkdir()

    def run(mode, source, dest):
        subprocess.run([exe, mode, source, dest], check=True)
        print(dest.name, mode, "complete", flush=True)

    def original():
        shutil.copyfile(s/"commits.bin", wiki/"commits.bin")
        vocab = load(tape(b)/"vocab.json")
        with (wiki/"stops.bin").open("xb") as f:
            write(f, [vocab.index(w) for w in ".?!,;:"])
        run("broad", tape(b)/"train.bin", wiki)
        assert digest(wiki/"cases.bin") == CASES

    def blank():
        rows = dataset(b, "train")
        present(coqa/"external.bin", rows, True)
        run("prepare", coqa/"external.bin", coqa)
        run("ordered", coqa/"train.bin", coqa)
        (coqa/"stats.json").rename(coqa/"ordered.json")
        run("sets", coqa/"train.bin", coqa)
        stats = load(coqa/"stats.json")
        assert stats["rows"] == sum(len(d["questions"]) for d in rows) == 108647
        assert stats["events"] == load(coqa/"ordered.json")["events"]
        run("broad", coqa/"train.bin", coqa)
        assert (coqa/"cases.bin").stat().st_size == 21*stats["offered"]

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(f) for f in (original, blank)]
        for job in jobs:
            job.result()
    assert before == check_parent(b)
    files = {str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file()}
    save(out/"training.json", dict(inputs=before, files=files, coqa=load(coqa/"stats.json"),
                                   ordered=load(coqa/"ordered.json")))
    print("Sealed training", digest(out/"training.json"), load(coqa/"stats.json"), flush=True)


def check(b, out):
    seal = load(out/"training.json")
    assert seal["inputs"] == check_parent(b)
    assert all(digest(out/path) == sha for path, sha in seal["files"].items())
    return seal


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB build.py BUILD_ROOT NEW_RUN")
    train(*map(Path, sys.argv[1:]))
