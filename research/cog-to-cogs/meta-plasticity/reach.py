"""Does reading further back make a decision more often right, and does more
experience make further back available?

Uses recorded validation decisions, which store how many units of history
each one read. Targets are split into words and non-words, because words
carry the topic. The `half` arm is the same fabric after half the rows.

Also counts the real transitions that no candidate of this fabric could
produce, because every candidate is an outcome recorded after the current
unit.

    python -IB reach.py TAPE_DIR RUN_DIR EVAL_DIR NEW_RECEIPT
"""
from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"plasticity"), str(HERE)]
from stream import digest, load, save
from gap import COMMIT, ABSENT, training_bigrams

ARMS = ("half", "learned", "blank")


def recorded(run, evals, arm):
    path = evals/f"{arm}-forced.bin"
    if not path.exists():
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"out.bin"
            subprocess.run([run/"fabric", "forced", evals/"forced.bin", run/arm, out], check=True)
            return out.read_bytes()
    return path.read_bytes()


def main(tape, run, evals, out):
    words = load(tape/"vocab.json")
    word = [bool(w and any(c.isalpha() for c in w)) for w in words]
    nonblank = [bool(w and w.encode().strip()) for w in words]
    seen = training_bigrams(run/"learned/state.bin")
    units = memoryview((evals/"forced.bin").read_bytes()).cast("I")
    result = {}
    for arm in ARMS:
        data = recorded(run, evals, arm)
        commits = COMMIT.iter_unpack(data)
        assert len(data) == 16*len(units)
        tables = {"words": Counter(), "non-words": Counter()}
        depth_sum, ceiling = 0, Counter()
        previous = ABSENT
        for y, (answer, depth, source, selected) in zip(units, commits, strict=True):
            if not y:  # The paired decision is the end-of-row one.
                previous = ABSENT
                continue
            if y != ABSENT and nonblank[y]:
                depth_sum += depth
                d = min(depth, 5)
                table = tables["words" if word[y] else "non-words"]
                table[d] += 1
                table[f"right {d}"] += answer == y
                if previous != ABSENT:
                    observed = (previous, y) in seen
                    ceiling["positions with a known predecessor"] += 1
                    ceiling["transition observed in training"] += observed
                    ceiling["right"] += answer == y
                    ceiling["right with an observed transition"] += answer == y and observed
            previous = y
        show = lambda c: {f"reads {k}{' or more' if k == 5 else ''}": [c[k], c[f"right {k}"]] for k in range(6)}
        total = sum(c[k] for c in tables.values() for k in range(6))
        result[arm] = dict(mean_history_units_read=round(depth_sum/total, 3), words=show(tables["words"]),
                           non_words=show(tables["non-words"]), ceiling=dict(ceiling))
    save(out, dict(measurements=result, reader=digest(Path(__file__)), common=digest(HERE/"gap.py"),
                   validation=digest(evals/"validation.json"), sealed=digest(run/"sealed.json")))
    for arm in ARMS:
        r = result[arm]
        c = r["ceiling"]
        print(arm, "mean units read", r["mean_history_units_read"], "| right", c["right"], "of", c["positions with a known predecessor"],
              "| transition observed", c["transition observed in training"], "| right with an observed transition", c["right with an observed transition"])
        for name in ("words", "non_words"):
            print("  ", name, " ".join(f"{k.replace('reads ', '')}: {v[1]/v[0]:.1%} of {v[0]}" for k, v in r[name].items()))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB reach.py TAPE_DIR RUN_DIR EVAL_DIR NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
