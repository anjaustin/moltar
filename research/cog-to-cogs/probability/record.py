"""Shared tape format and frozen MEM handoff. Use observe.py to record a run."""
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fit import (DOC, RAILS, codes, compare_tree, digest, save, scoring,
                 sources, verify, write)
from records import ABSENT, verify as verify_rails

SEEDS = (1, 2, 3, 4)
MEM = "document-class"


def parts(raw):
    return raw.decode().split(" ") if raw else []


def send(f, seq):
    for x in seq:
        write(f, (len(x)+1, *codes(x)))
    write(f, (0,))


def read(f):
    source, depth, n = struct.unpack("<III", f.read(12))
    assert source <= 3
    s = None
    if n:
        s = "".join(chr(c-1) for c in struct.unpack(f"<{n-1}I", f.read(4*(n-1))))
        assert " " not in s
    return source, depth, s


def responses(path):
    with path.open("rb") as f:
        while f.peek(1):
            seq = []
            while True:
                seq.append(read(f))
                if seq[-1][2] is None:
                    break
            yield seq


def handoffs(doc, src, dest, prompts):
    # Run the original MEM on the prompts alone. Exactly one word or a
    # missing forecast crosses the process boundary, along with the prompt.
    subprocess.run([doc/"run/fabric", "forced", src, doc/"run"/MEM, dest], check=True)
    records = struct.iter_unpack("<4I", dest.read_bytes())
    answers = []
    for prompt in prompts:
        for _ in range(len(prompt)+1):
            answer = next(records)[0]
        answers.append(answer)
    assert next(records, None) is None
    return answers


def free(run, src, dest, arm, seed):
    policy = "history" if arm == "handoff" else arm
    subprocess.run([run/"gen", "free", run, src, dest, policy, str(seed)], check=True)


def lock(tape, doc, rails, run):
    sealed = verify(tape, run)
    original = verify_rails(tape, doc, rails)
    tree = compare_tree(run, doc/"run"/MEM/"state.bin")
    assert tree["events"] == sealed["stats"]["events"]
    return dict(gen=digest(run/"sealed.json"), doc=original["inputs"]["sealed"],
                split=digest(rails/"recordings.json"), tree=tree,
                sources=sources([HERE/"record.py", RAILS/"results.json", DOC/"topic.py",
                                 Path(scoring.__file__)]),
                validation=scoring.FILES["validation"][1])
