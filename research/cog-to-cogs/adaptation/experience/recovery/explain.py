"""Compare decisions for a follow-up example, without loading model weights."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation as v


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("indices", nargs="*", type=int, default=[40, 68, 414, 418],
                        help="zero-based follow-up requests (0–767)")
    args = parser.parse_args()
    rows, _, records, _ = v.load()
    votes, old, updated = v.p1.calibration(), v.d.history()[0], v.p1.seed()
    for i in args.indices:
        if not 0 <= i < len(rows):
            parser.error(f"choose a row from 0 to {len(rows)-1}")
        row = rows[i]
        case = v.d.parse(row)
        choices, result = v.predictions(case, records[i], votes, old, updated)
        print(f'[{i}] {case.body}\nWhen does bus {case.route} leave now?')
        print("  P0 (same vocabulary):", choices["baseline"] or "withheld")
        print("  Focused reading:", choices["focus"] or "withheld")
        print("  First P1:", choices["p1"] or "withheld")
        print("  Revised, 128 lessons:", choices["verified128"] or "withheld")
        print("  Revised, 140 lessons:", choices["verified140"] or "withheld",
              f"({result.decision.reason})")
        if result.gap is not None:
            print(f"  First-position margin: {result.gap:+.3f}; probe votes: "
                  f"{result.support[0]} first, {result.support[1]} second")
        print("  Withdrawal rule + cached votes:", choices["substitution"] or "withheld")
        print("  Expected:", row["gold"], end="\n\n")


if __name__ == "__main__":
    main()
