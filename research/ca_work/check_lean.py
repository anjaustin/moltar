"""Lean source and axiom checks, followed by seven in-memory negative controls."""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ca_routing"))
from check_proofs import check, run

CHANGES = (
    ("(!blocked, !next, !next)", "(!blocked, next, !next)"),
    ("4*l.toNat+2*r.toNat", "4*l.toNat"),
    ("true :: _ => 2", "true :: _ => 3"),
    ("live && !x", "live && x"),
    ("2*children + messages", "children + messages"),
    ("2 ≤ (!a).toNat", "1 ≤ (!a).toNat"),
    ("a ∈ pulses, a.testBit i = false", "a ∈ pulses, a.testBit i = true"),
)


def verify(lean):
    path = HERE / "Work.lean"
    if check(lean, path) != 18:
        raise ValueError("unexpected theorem count")
    source = path.read_text()
    for old, new in CHANGES:
        if source.count(old) != 1:
            raise ValueError("mutation site changed: "+old)
        result = run(lean, source.replace(old, new))
        if not result.returncode or not re.search(r"error: (Tactic |unsolved goals|omega )", result.stdout):
            raise ValueError(f"expected a failed proof after {new}\n{result.stdout}{result.stderr}")
    print(len(CHANGES), "deliberate mutations rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    verify(parser.parse_args().lean)
