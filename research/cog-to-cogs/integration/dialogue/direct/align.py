"""Re-run the original protocol with one change: keep the question state until credit closes."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn_direct import HERE, build, check, digest, files, fit, load, pin, present, save
from score_direct import ABSENT, block, replies, vector

FIRST = "96c771d59c2c4c7da02d17ce95480144f8a69cc907a8844248c991cea3527395"


def aligned():
    # Keep the earlier implementation and its receipts independently reproducible.
    source = (HERE/"direct.cpp").read_text()
    advance = "                mem.prior = r.selected;\n                mem.turn = increment(mem.turn);\n"
    end = "                remaining = sub(remaining,1);\n"
    assert source.count(advance) == source.count(end) == 1
    return source.replace(advance, "").replace(end, advance+end)


def timing(folder, arm):
    """Compare the actual pre-disclosure choice to the update bit on each turn."""
    counts = Counter()
    with (folder/(arm+".credit")).open("rb") as f:
        for selected, *_ in replies(folder/(arm+".bin")):
            target, _ = block(f, "<II")
            vector(f)
            changed, *_ = block(f, "<5I")
            assert changed in (0, 2)
            if target == ABSENT:
                assert not changed
                counts["unlabelled"] += 1
            elif selected == target:
                counts["updated_correct" if changed else "kept_correct"] += 1
            else:
                counts["updated_wrong" if changed else "missed_wrong"] += 1
        assert not f.read(1)
    assert sum(counts.values()) == 108647
    return counts


def compile_source(b, prior, source, dest, flags=()):
    s, g = b/"wikitext2-sets", build.parent(b)
    args = ["clang++", *build.FLAGS, *flags]
    for path in (HERE, HERE.parent, prior, s, s/"logic", build.SETS, g/"one", g/"run"):
        args.extend(["-I", path])
    assert not dest.exists()
    subprocess.run([*args, source, "-o", dest], check=True)


def train(b, prior, out):
    assert digest(HERE/"results.json") == FIRST
    old = load(HERE/"results.json")
    lock = pin(b, prior)
    assert lock == old["inputs"]["inputs"]
    assert digest(HERE/"score_direct.py") == old["frozen"]["scorer"]
    out.mkdir(parents=True)
    d = out/"train"
    d.mkdir()
    save(out/"inputs.json", lock)
    source = d/"aligned.cpp"
    source.write_text(aligned())
    change = dict(original=FIRST, transform=digest(HERE/"align.py"), source=digest(source))
    save(out/"change.json", change)
    compile_source(b, prior, source, d/"reader")
    present(b, d)
    for name in ("full.tape", "answer.tape"):
        assert digest(d/name) == old["inputs"]["files"][name]
    fit(d/"reader", d, d)
    for arm in ("full", "answer"):
        counts = timing(d, arm)
        print(arm, counts)
        assert counts["updated_correct"] == counts["missed_wrong"] == 0
    assert lock == pin(b, prior) and change["source"] == digest(source)
    assert change["transform"] == digest(HERE/"align.py")
    save(out/"trained.json", dict(inputs=lock, change=change, files=files(d), compiler=subprocess.check_output(
        ["clang++", "--version"], text=True).splitlines()[0], flags=build.FLAGS))
    print("Aligned training seal", check(b, prior, out))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB align.py BUILD_ROOT PRIOR NEW_RUN")
    train(*map(Path, sys.argv[1:]))
