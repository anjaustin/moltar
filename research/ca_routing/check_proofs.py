"""Check the routing proofs and optionally replay the learning and AIE mutations.

All modules here use a single namespace and unqualified theorem declarations.
Lean reads the source plus the axiom queries from stdin. No source is rewritten.
"""

import argparse
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED = {"propext", "Quot.sound", "Classical.choice"}
MUTATIONS = {
    "LearningCells": (
        ("def cell := tick 8 3 1", "def cell := tick 8 2 1"),
        ("pulse enable 8 + (tap t3 4).toNat", "pulse enable 8 + (tap t4 4).toNat"),
        ("let pos := tap t5 4", "let pos := tap t6 4"),
        ("pulse left 4 + pulse right 2", "pulse left 4"),
        ("(false :: xs)))", "(true :: xs)))"),
    ),
    "Learning": (
        ("if y then !strict || z else !z", "if y then !strict || z else z"),
        ("x.2.1 ^^ x.2.2.1", "x.2.1 ^^ x.2.2.2"),
    ),
    "NativeLimit": (("r < k", "r ≤ k"),),
    "NativePair": (
        ("q (a + 2*f.u - f.k)", "q (a + 2*f.u - 3*f.k)"),
        ("(out i).stored % 2 == 1", "(out i).stored > 0"),
        ("(out j).e1 == 1", "(out j).e0 == 1"),
    ),
    "Bare": (("mark (!cut) 2 8", "mark cut 2 8"), ("output t9 =", "output t8 =")),
}


def run(lean, source):
    return subprocess.run([lean, "--stdin"], check=False, input=source, capture_output=True, text=True)


def check(lean, path):
    source = path.read_text()
    namespace, = re.findall(r"^namespace (\w+)$", source, re.MULTILINE)
    names = {namespace+"."+n for n in re.findall(r"^theorem ([\w']+)", source, re.MULTILINE)}
    if not names:
        raise ValueError(f"no theorems in {path}")
    result = run(lean, source+"\n"+"".join(f"#print axioms {n}\n" for n in sorted(names)))
    if result.returncode or result.stderr:
        raise ValueError(f"{path} failed:\n{result.stdout}{result.stderr}")
    seen = set()
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"'(.+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])", line)
        if not match or (match[2] and not set(match[2].split(", ")) <= ALLOWED):
            raise ValueError(f"{path}: unexpected diagnostic or axiom: {line}")
        seen.add(match[1])
    if seen != names:
        raise ValueError(f"{path}: unmatched theorem names {seen ^ names}")
    print(path.name, len(names), "checked", flush=True)
    return len(names)


def challenge(lean):
    rejected = 0
    for stem, changes in MUTATIONS.items():
        source = (HERE / (stem+".lean")).read_text()
        for old, new in changes:
            if source.count(old) != 1:
                raise ValueError(f"{stem}: mutation site changed: {old}")
            result = run(lean, source.replace(old, new))
            if not result.returncode or not re.search(r"error: (Tactic |unsolved goals|omega )", result.stdout):
                raise ValueError(f"{stem}: expected a proof failure after {old} → {new}\n"
                                 f"{result.stdout}{result.stderr}")
            rejected += 1
    print(rejected, "deliberate mutations rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean", help="path to Lean 4.23.0")
    parser.add_argument("--mutations", action="store_true")
    args = parser.parse_args()
    proofs = sorted(HERE.glob("*.lean"))
    if not proofs:
        raise ValueError("no Lean files found")
    print(sum(check(args.lean, p) for p in proofs), "theorems in", len(proofs), "files")
    if args.mutations:
        challenge(args.lean)
