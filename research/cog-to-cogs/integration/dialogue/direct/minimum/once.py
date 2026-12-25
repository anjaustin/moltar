"""Audit immediate behavior after one real answer, including the full competing choice set."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix import ABSENT, HERE, TOTAL, block, build, digest, files, lock, normalize, replies, save, vector
from align import compile_source
from score_direct import Evidence


def check(b, folder):
    before = replies(folder/"before.bin")
    after = replies(folder/"after.bin")
    routes = {"recall": Counter(), "pointer": Counter()}
    choice = {"sentence": Counter(), "opening": Counter()}
    with (folder/"feedback.bin").open("rb") as feedback, (folder/"choices.bin").open("rb") as choices:
        for row in build.dataset(b, "train"):
            mem = Evidence(row["story"])
            for a in row["answers"]["input_text"]:
                initial, final = next(before), next(after)
                assert initial == (0, 0, ABSENT, (0,), mem.lines[0][:1])
                target, exact = block(feedback, "<II")
                positions = vector(feedback)
                focus, route, start, _, _ = block(feedback, "<5I")
                assert not exact and bool(positions) == (target != ABSENT)
                assert route == int(not positions) == final[1]
                y = build.tokens(a)
                gold = normalize(a)
                if positions:
                    assert [mem.lines[target][j] for j in positions] == y
                    assert [mem.lines[final[0]][j] for j in final[3]] == final[4]
                    for which, label, writes in (("sentence", target, focus), ("opening", positions[0], start)):
                        at, best, norm = block(choices, "<IIQ")
                        assert at == label and writes == 2*int(at != 0)
                        if which == "sentence":
                            assert best == final[0]
                        elif final[0] == target:
                            assert best == final[3][0]
                        stats = choice[which]
                        stats["trials"] += 1
                        stats["initial_correct"] += at == 0
                        stats["initial_wrong"] += at != 0
                        stats["beats_previous"] += norm > 0
                        stats["corrected_among_all"] += at != 0 and best == at
                        stats["still_wrong"] += best != at
                        stats["indistinguishable"] += at != 0 and norm == 0
                else:
                    assert not focus and not start and final[4] == y
                c = routes["pointer" if positions else "recall"]
                old = normalize(" ".join(initial[4])) == gold
                new = final[2] == ABSENT and normalize(" ".join(final[4])) == gold
                c["trials"] += 1
                c["initial_correct"] += old
                c["correct"] += new
                c["gained"] += new and not old
                c["lost"] += old and not new
                c["literal"] += final[2] == ABSENT and y == final[4]
                c["cycles"] += final[2] != ABSENT
                c["single_word"] += len(y) == 1
                c["single_correct"] += len(y) == 1 and new
        assert next(before, None) is next(after, None) is None
        assert not feedback.read(1) and not choices.read(1)
    assert sum(v["trials"] for v in routes.values()) == TOTAL
    return dict(routes=routes, choice=choice)


def once(b, prior, run, dest):
    inputs = lock(b, prior, run)
    dest.mkdir(parents=True)
    head, divider, _ = (run/"train/aligned.cpp").read_text().partition("\nint main(")
    assert divider and head.endswith("} // namespace direct\n")
    (dest/"learner.h").write_text(head)
    source = dest/"once.cpp"
    source.write_bytes((HERE/"once.cpp").read_bytes())
    compile_source(b, prior, source, dest/"once")
    frozen = dict(inputs=inputs, audit=digest(HERE/"once.py"), files=files(dest))
    save(dest/"frozen.json", frozen)
    outputs = dest/"trials"
    outputs.mkdir()
    subprocess.run([dest/"once", run/"train/answer.tape", outputs], check=True)
    records = files(outputs)
    save(dest/"recorded.json", dict(frozen=digest(dest/"frozen.json"), records=records))
    results = check(b, outputs)
    assert inputs == lock(b, prior, run) and records == files(outputs)
    save(dest/"results.json", dict(recorded=digest(dest/"recorded.json"), **results))
    print(results)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB once.py BUILD_ROOT PRIOR RUN NEW_DIRECTORY")
    once(*map(Path, sys.argv[1:]))
