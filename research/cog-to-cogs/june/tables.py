"""Render the two frozen splits without rounded scores or estimated rates."""
import argparse
import json
from pathlib import Path

NAMES = {31077: "Welsh", 3979: "English"}
LABELS = {"language": "Natural language answer", "even_first": "Even or odd?",
          "odd_first": "Odd or even?", "faithful": "Faithful list", "exception": "Contradictory list"}


def render(report):
    print("# All June comparisons")
    print()
    print("Generated from the sealed results by [tables.py](tables.py). The [protocol](PROTOCOL.md) specifies the split.")
    print("Rules 00 and 01 assign Welsh to even dates. Rules 10 and 11 assign English to even dates.")
    print("The second digit says which clause appears first: 0 for even, 1 for odd.")
    print()
    print("In the first two tables of each split, a rule column counts correct replies or correct next tokens.")
    print("A pair holds the first language fixed and reverses the assignment. The direct parity target stays the same.")
    print("The **all four** column counts dates with four successes. **Reached** counts exact natural prefixes.")
    print()
    print("The last table compares every even date to every odd date using the signed score difference for even.")
    print("The three counts give greater than, equal to and less than. A correct sign favors the right parity at zero.")
    print("The mean combines all four rules on the same date, after orienting the language scores toward the even choice.")
    print("Binary64 uses the original final activation with the stored weights, bypassing final activation quantization.")
    for key, header in (("remaining", "Other 28 dates"), ("discovery", "14 and 15 June")):
        stats = report[key]
        n = stats["n"] // 4
        print()
        print("##", header)
        print()
        print("| Complete answer | Correct | Error | Missing | Prior | 00 | 01 | 10 | 11 | Both /%d | All four /%d |" %
              (2 * n, n))
        print("|---|" + "---:|" * 10)
        for name, x in stats["turns"].items():
            grades = x["grades"]
            print("|", LABELS[name], "|", grades.get("S", 0), "|", grades.get("C", 0) + grades.get("C!", 0),
                  "|", grades.get("M", 0), "|", x["prior"], "|", " | ".join(map(str, x["by_rule"].values())),
                  "|", x["both"], "|", x["all_rules"], "|")
        print()
        print(f"Both direct answers correct: {stats['both_keys']}/{4*n}. All three correct: {stats['all_three']}/{4*n}.")
        print()
        print("| Next token | Reached | 00 | 01 | 10 | 11 | Both /%d | All four /%d |" % (2*n, n))
        print("|---|" + "---:|" * 7)
        for name, x in stats["positions"].items():
            print("|", LABELS[name], "|", x["reached"], "|", " | ".join(map(str, x["by_rule"].values())),
                  "|", x["both"], "|", x["all_rules"], "|")
        print()
        seq = stats["exception_11"]
        print("Contradictory list, rule 11, in date order:", ", ".join(NAMES.get(i, str(i)) for i in seq["winners"]) + ".")
        print("Incorrect dates:", (", ".join(map(str, seq["wrong"])) or "none") + ".")
        print()
        print("| Comparison | Rule | Correct signs /%d | Zero | > / = / < | Binary64 signs /%d | Zero | > / = / < |" %
              (n, n))
        print("|---|---|" + "---:|" * 6)
        for name, x in stats["positions"].items():
            for code in ("00", "01", "10", "11", "mean"):
                values = []
                for which in ("margin", "dense"):
                    t = x[which][code]
                    assert t["greater"] + t["equal"] + t["less"] == (n // 2) ** 2
                    values.extend([str(t["sign"]), str(t["zero"]), f"{t['greater']} / {t['equal']} / {t['less']}"])
                print("|", LABELS[name], "|", code, "|", " | ".join(values), "|")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(json.loads((parser.parse_args().root / "results.json").read_bytes()))
