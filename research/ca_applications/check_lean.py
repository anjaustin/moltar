"""Check all application theorems and reject seven in-memory mutations."""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ca_routing"))
from check_proofs import check, run

CHANGES = (
    ("if a = b then ys", "if a = b then a :: ys"),
    ("v ∈ ys ↔ v ∈ xs ∧ b < v", "v ∈ ys ↔ v ∈ xs ∧ b ≤ v"),
    ("n*b+j", "n*b+i"),
    ("a.toNat + s.toNat", "a.toNat + a.toNat"),
    ("d ^^ prev) :: recover", "d) :: recover"),
    ("q-b > 0", "q-b > 1"),
    ("2*fire f l + 2*fire f r", "0*fire f l + 2*fire f r"),
)


def verify(lean):
    path = HERE / "Applications.lean"
    if check(lean, path) != 12:
        raise ValueError("unexpected theorem count")
    source = path.read_text()
    for before, after in CHANGES:
        if source.count(before) != 1:
            raise ValueError(f"missing mutation site: {before}")
        result = run(lean, source.replace(before, after))
        if not result.returncode or not re.search(r"error: (Tactic |unsolved goals|omega )", result.stdout):
            raise ValueError(f"expected proof failure: {before} → {after}\n{result.stdout}{result.stderr}")
    print(len(CHANGES), "deliberate mutations rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    verify(parser.parse_args().lean)
