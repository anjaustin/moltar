"""Lean 4.23.0. Reuse the original axiom checker and mutate only in memory."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ca_routing"))
from check_proofs import check, run

CHANGES = (
    ("if a = b then a else none", "forced a b"),
    ("u && !bit", "u && bit"),
    ("singleWrite (bit ^^ u) us", "singleWrite bit us"),
    ("[true, true, true] = finish", "[true, true] = finish"),
)


def verify(lean):
    path = HERE / "Audit.lean"
    if check(lean, path) != 9:
        raise ValueError("unexpected theorem count")
    source = path.read_text()
    for old, new in CHANGES:
        if source.count(old) != 1:
            raise ValueError(f"changed site: {old}")
        result = run(lean, source.replace(old, new))
        if result.returncode == 0 or "error: unsolved goals" not in result.stdout:
            raise ValueError(f"expected proof failure: {old}\n{result.stdout}{result.stderr}")
    print(len(CHANGES), "mutations rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    verify(parser.parse_args().lean)
