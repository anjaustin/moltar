"""Exercise the standalone shared library and CLI without NumPy or llama.cpp."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

from fixtures import cases
from redteam import cases as audit_cases
from redteam_cases import final_check, followup, holdout, measurements, transfer_check
from reserve import PAIRS
from transfer import trials


def check_library(folder):
    rows = cases()
    for question, yes, no in PAIRS:
        for doc, label in ((yes, 1), (no, 0)):
            rows.append(dict(question=question, document=doc, supported=label, split="reserve"))
    pairs = "".join(f"{row['question']}\t{row['document']}\n" for row in rows)
    result = subprocess.check_output([folder/"test_evidence", "--pairs"], input=pairs.encode(),
                                     timeout=60).splitlines()
    assert len(result) == len(rows)
    digest = hashlib.sha256()
    correct = {"test": 0, "reserve": 0}
    for row, value in zip(rows, map(int, result)):
        digest.update(struct.pack("<i", value))
        if row["split"] in correct:
            correct[row["split"]] += (value >= 0) == row["supported"]
    # floor(1000 * margins.lexical_linear), in the original fit's case order.
    assert len(rows) == 3732 and correct == {"test": 308, "reserve": 15}
    assert digest.hexdigest() == "4e0cfa14c91462ed2f070aeaf8cde431e47e6d76ae57d2341ecde3955d8ea0f3"
    print(f"PASS: {len(rows)} lexical margins match the original fitted control")


def check_aligned(folder, cases_file):
    """Optional raw-vector replay after train-evidence, or from an archived fit."""
    import ctypes as ct

    suffix = "dylib" if sys.platform == "darwin" else "so"
    score = ct.CDLL(str(folder / f"libmoltar_evidence.{suffix}")).mev_score
    score.argtypes = [ct.c_int, ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(ct.c_int32)]
    score.restype = ct.c_int
    rows = json.loads(cases_file.read_bytes())
    assert len(rows) == 3732
    digest = hashlib.sha256()
    for i, row in enumerate(rows):
        features = row["features_with_score"][1:]  # Exclude the retrieval score.
        assert len(features) == 18
        value = ct.c_int32()
        assert score(1, (ct.c_double * 18)(*features), 18, ct.byref(value)) == 1, i
        assert value.value == math.floor(1000 * row["margins"]["projection"]), i
        digest.update(struct.pack("<i", value.value))
    assert digest.hexdigest() == "67620990ffb25a5b6022aab38d9bf741ede3801e46d564caa651e832605d2509"
    print(f"PASS: {len(rows)} aligned margins match the original fitted projection")


def check_cli(folder):
    def run(*args, valid=True):
        p = subprocess.run([folder/"moltar-evidence", *args], capture_output=True, text=True, timeout=10)
        if not valid:
            assert p.returncode == 1 and not p.stdout and p.stderr
            return
        assert p.returncode == 0 and not p.stderr, p.stderr
        return json.loads(p.stdout)

    q, yes, no = "How much is the pass?", "The pass costs 12 dollars.", "The pass is valid on Friday."
    assert run("--lexical", q, no, yes, yes) == dict(
        profile="lexical-v1", margins=[-6783, 6089, 6089], decision="select", selected=1)
    assert run("--lexical", q, no)["decision"] == "abstain"
    assert run("--guarded", q, no, yes)["selected"] == 1
    assert run("--guarded", q, yes, "The pass costs 13 dollars.")["decision"] == "abstain"
    assert run("--guarded", q, yes + " That statement is false.")["decision"] == "abstain"
    for text, decision in (("The weight of the crate is 3 kg.", "select"),
                           ("The weight on the crate is 3 kg.", "abstain"),
                           ("The crate is on a 3 kg weight.", "abstain")):
        guarded = run("--guarded", "How heavy is the crate?", text)
        assert guarded["margins"] == [6089] and guarded["decision"] == decision
    for relation in ("of", "on", "in"):
        for source in ("of", "on", "in"):
            result = run("--guarded", f"What is the weight {relation} the crate?",
                         f"The weight {source} the crate is 3 kg.")
            assert result["decision"] == ("select" if source == relation else "abstain")
    # Same lexical features in both directions. Only the ordered claim can pass.
    count = "How many managers supervise engineers?"
    for text, decision in (("4 managers supervise engineers.", "select"),
                           ("Engineers supervise 4 managers.", "abstain")):
        raw = run("--lexical", count, text)
        assert raw["margins"] == [6089] and raw["decision"] == "select"
        guarded = run("--guarded", count, text)
        assert guarded["margins"] == raw["margins"] and guarded["decision"] == decision
        assert guarded["selected"] == (0 if decision == "select" else None)
    assert run("--lexical", "What color is it?", yes)["decision"] == "bypass"
    assert run("--lexical", "What temperature is required for the red glaze?",
               "Fire the red glaze at 980 °C.")["decision"] == "defer"
    vector = "1 1 1 1 1 1 1 0 0 0 0.9394925534725189 0.9184281826019287 0.9621520638465881 " \
             "0.01618070857555785 0.8333333333333334 1.041453874828161 0.9394925534725189 0.9394925534725189"
    assert run("--aligned", *vector.split()) == dict(
        profile="aligned-v1", margins=[4068], decision="select", selected=0)
    for arg in ("NaN", "inf", "1e800", "", "0.123bad", "-999"):
        run("--aligned", arg, *vector.split()[1:], valid=False)
    run("--aligned", *vector.split()[:-1], valid=False)
    run("--lexical", q, *([yes] * 6), valid=False)
    run("--lexical", q, "", valid=False)
    run("--lexical", "What color is it?", yes, "", valid=False)
    run("--lexical", q, " \t\n", valid=False)
    run("--lexical", b"How much is the pass?\xff", yes, valid=False)
    run("--lexical", "Who?", yes, b"\xed\xa0\x80", valid=False)
    run("--aligned", *vector.split()[:14], ".999", *vector.split()[15:], valid=False)
    print("PASS: CLI profiles, all four decisions, JSON and invalid input")

    selected = {"present": [], "absent": []}
    for row in trials():
        result = run("--lexical", row["question"], *row["docs"])
        if result["decision"] == "select":
            selected[row["edit"]].append(row["item"])
            # In these pairs the fact trades places with the background.
            assert result["selected"] == 1 - row["item"] % 2
    assert selected["present"] == [1, 2, 3, 6, 7, 8, 9, 10, 11]
    assert selected["absent"] == [1, 8]
    print("Lexical v1 transfer: selected 9/12 supported and 2/12 unsupported passages")

    # No fitting uses this file. The six seven-passage trials require the
    # public array API or live retrieval; the CLI accepts at most five.
    kept = 0
    for row in audit_cases():
        if row["group"] == "route" or len(row["docs"]) > 5:
            continue
        raw = run("--lexical", row["question"], *row["docs"])
        guarded = run("--guarded", row["question"], *row["docs"])
        assert guarded["margins"] == raw["margins"]
        if guarded["selected"] is not None:
            assert guarded["selected"] == raw["selected"] == row["source"], row["id"]
            kept += 1
        if row["edit"] in ("direct", "replacement"):
            assert guarded["decision"] == "select", row["id"]
        if row["group"] != "supported":
            assert guarded["decision"] in ("abstain", "defer"), row["id"]
    assert kept == 23
    print("PASS: guarded lexical policy kept 23/54 supported passages; 0/42 unsupported selections")

    for group, expected in ((followup, 6), (holdout, 12), (final_check, 10),
                            (measurements, 11), (transfer_check, 9)):
        kept = 0
        for row in group():
            raw = run("--lexical", row["question"], *row["docs"])
            guarded = run("--guarded", row["question"], *row["docs"])
            assert guarded["margins"] == raw["margins"]
            if guarded["decision"] == "select":
                assert row["gold"] and guarded["selected"] == raw["selected"] == 0, row["id"]
                kept += 1
            else:
                assert guarded["decision"] in ("abstain", "defer"), row["id"]
        assert kept == expected, (group.__name__, kept)
    print("PASS: 120 additional lexical regression cases, both policies")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--cases", type=Path, help="Optional cases.json from the reference fit")
    args = parser.parse_args()
    root = args.build.resolve()
    check_library(root)
    check_cli(root)
    if args.cases:
        check_aligned(root, args.cases)
