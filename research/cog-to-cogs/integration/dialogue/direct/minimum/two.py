"""Check whether an observed two-turn sequence suffices to learn continuation and END."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix import ABSENT, HERE, build, digest, files, lock, replies, save
from align import compile_source
from score_direct import Evidence


def check(b, dest):
    c = Counter()
    output = replies(dest/"after.bin")
    for row in build.dataset(b, "train"):
        if len(row["questions"]) < 2:
            c["excluded_short"] += 1
            continue
        mem = Evidence(row["story"])
        c["stories"] += 1
        matches = []
        for text in row["answers"]["input_text"][:2]:
            a = build.tokens(text)
            at, recalled, cycle, indices, y = next(output)
            if not recalled:
                assert [mem.lines[at][p] for p in indices] == y
            c["turns"] += 1
            c["multi_target"] += len(a) > 1
            c["cycles"] += cycle != ABSENT
            valid = not recalled and cycle == ABSENT and len(y) > 1
            c["multi_pointer_ended"] += valid
            c["multi_pointer_literal"] += valid and a == y
            matches.append(valid and a == y)
        c["at_least_one"] += any(matches)
        c["both"] += all(matches)
    assert next(output, None) is None
    return c


def two(b, prior, run, dest):
    inputs = lock(b, prior, run)
    dest.mkdir(parents=True)
    head, divider, _ = (run/"train/aligned.cpp").read_text().partition("\nint main(")
    assert divider and head.endswith("} // namespace direct\n")
    (dest/"learner.h").write_text(head)
    src = dest/"two.cpp"
    src.write_bytes((HERE/"two.cpp").read_bytes())
    compile_source(b, prior, src, dest/"two")
    save(dest/"frozen.json", dict(inputs=inputs, audit=digest(HERE/"two.py"),
                                 plan=digest(HERE/"STOP.md"), files=files(dest)))
    d = dest/"trials"
    d.mkdir()
    subprocess.run([dest/"two", run/"train/answer.tape", d], check=True)
    recorded = files(d)
    save(dest/"recorded.json", dict(frozen=digest(dest/"frozen.json"), records=recorded))
    counts = check(b, d)
    assert inputs == lock(b, prior, run) and recorded == files(d)
    save(dest/"results.json", dict(recorded=digest(dest/"recorded.json"), counts=counts))
    print(counts)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB two.py BUILD_ROOT PRIOR RUN NEW_DIRECTORY")
    two(*map(Path, sys.argv[1:]))
