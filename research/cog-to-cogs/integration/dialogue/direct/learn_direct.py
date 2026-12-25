"""Present the complete CoQA training stream twice, with and without evidence labels."""
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import build, files, digest, load, save
from metrics import ABSENT

PLAN = "2733ab155a5957f07d71f860b4ad4fa4a9d4bed15b074cb86b2027c989c45415"
PRIOR = "372687335ba71f94a8b7e5bfda55bb9e6c487ff56d7f32de568ed30d7391e4b3"
ARMS = ("full", "answer", "lexical", "first", "adjacent", "pooled", "point", "questions", "reset")


def pin(b, prior):
    assert digest(HERE/"PLAN.md") == PLAN and digest(HERE.parent/"results.json") == PRIOR
    ref = load(HERE.parent/"results.json")
    assert build.check_parent(b) == ref["training"]["inputs"]
    assert digest(prior/"sealed.h") == ref["training"]["files"]["sealed.h"]
    assert digest(prior/"responses.json") == ref["responses"]
    assert digest(prior/"free/questions.bin") == load(prior/"responses.json")["files"]["questions.bin"]
    return dict(plan=PLAN, parent=PRIOR, revision=build.REV, train=build.FILES["train"][1],
                header=digest(prior/"sealed.h"), sources=build.sources(
                    [HERE/n for n in ("direct.cpp", "votes.h", "features.h", "learn_direct.py")]
                    + [HERE.parent/n for n in ("metrics.py", "paths.h", "build.py")]))


def compile_reader(b, prior, dest, extra=()):
    s = b/"wikitext2-sets"
    g = build.parent(b)
    args = ["clang++", *build.FLAGS, *extra]
    for path in (HERE.parent, prior, s, s/"logic", build.SETS, g/"one", g/"run"):
        args.extend(["-I", path])
    assert not dest.exists()
    subprocess.run([*args, HERE/"direct.cpp", "-o", dest], check=True)


def fields(story, answers):
    matches = list(re.finditer(r"\w+|[^\w\s]", story.lower()))
    assert [m.group() for m in matches] == build.tokens(story)
    starts = [m.start() for m in matches]
    ends = [m.end() for m in matches]
    for s, e in zip(answers["answer_start"], answers["answer_end"], strict=True):
        if not 0 <= s < e <= len(story):
            yield ABSENT, ABSENT, ABSENT
            continue
        # Preserve the distinction between overlap (attention) and whole
        # token containment. Unicode lowercasing can expand a character.
        a, z = len(story[:s].lower()), len(story[:e].lower())
        at = bisect_right(ends, a)
        yield (at if at < len(starts) and starts[at] < z else ABSENT,
               bisect_left(starts, a), bisect_right(ends, z))


def present(b, out):
    rows = build.dataset(b, "train")
    n = sum(len(d["questions"]) for d in rows)
    assert n == 108647
    with (out/"full.tape").open("xb") as full, (out/"answer.tape").open("xb") as weak:
        for f in (full, weak):
            build.write(f, [n])
        for row in rows:
            story = row["story"]
            for f in (full, weak):
                build.send(f, build.tokens(story))
            labels = fields(story, row["answers"])
            for q, a, offsets in zip(row["questions"], row["answers"]["input_text"], labels, strict=True):
                for f in (full, weak):
                    build.write(f, [1])
                    build.send(f, build.tokens(q))
                    if f is full:
                        build.write(f, offsets)
                    build.send(f, build.tokens(a))
            for f in (full, weak):
                build.write(f, [0])
    assert (out/"full.tape").stat().st_size-(out/"answer.tape").stat().st_size == 12*n


def fit(exe, inputs, out):
    def run(name):
        subprocess.run([exe, "train", inputs/(name+".tape"), out/name, name, "-"], check=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, ("full", "answer")))


def train(b, prior, out):
    lock = pin(b, prior)
    out.mkdir(parents=True)
    d = out/"train"
    d.mkdir()
    save(out/"inputs.json", lock)
    compile_reader(b, prior, d/"reader")
    present(b, d)
    fit(d/"reader", d, d)
    assert lock == pin(b, prior)
    save(out/"trained.json", dict(inputs=lock, files=files(d), compiler=subprocess.check_output(
        ["clang++", "--version"], text=True).splitlines()[0], flags=build.FLAGS))
    print("Training seal", digest(out/"trained.json"))


def check(b, prior, out):
    info = load(out/"trained.json")
    assert info["inputs"] == pin(b, prior)
    assert info["files"] == files(out/"train")
    return digest(out/"trained.json")


def record(exe, training, tape, dest):
    def run(arm):
        model = "answer" if arm == "answer" else "full"
        subprocess.run([exe, "free", tape, dest/arm, arm, training/(model+".model")], check=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, ARMS))


def frozen(b, prior, out):
    return dict(trained=check(b, prior, out), scorer=digest(HERE/"score_direct.py"),
                prompts=digest(prior/"free/questions.bin"), arms=list(ARMS))


def free(b, prior, out):
    lock = frozen(b, prior, out)
    save(out/"frozen.json", lock)
    d = out/"free"
    d.mkdir()
    with (d/"questions.tape").open("xb") as f:
        build.write(f, [load(prior/"responses.json")["turns"]])
        f.write((prior/"free/questions.bin").read_bytes())
    record(out/"train/reader", out/"train", d/"questions.tape", d)
    assert lock == frozen(b, prior, out)
    save(out/"committed.json", dict(frozen=digest(out/"frozen.json"), files=files(d)))
    print("Free seal", digest(out/"committed.json"))


def sealed(b, prior, out):
    assert frozen(b, prior, out) == load(out/"frozen.json")
    assert load(out/"committed.json") == dict(frozen=digest(out/"frozen.json"), files=files(out/"free"))
    return digest(out/"committed.json")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB learn_direct.py train|free BUILD_ROOT PRIOR RUN")
    {"train": train, "free": free}[sys.argv[1]](*map(Path, sys.argv[2:]))
