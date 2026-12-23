"""Retrospective isolation of the reader from generation and omission checks."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent


def check(tool):
    cases, rows = (list(map(json.loads, (HERE/(name+".jsonl")).read_bytes().splitlines()))
                   for name in ("cases", "answers"))
    assert len(cases) == len(rows) == 116
    outcomes = Counter()
    for i, (c, row) in enumerate(zip(cases, rows)):
        assert row["i"] == c["i"] == i
        result = row["host"]["reply"]
        docs = ["d"+c["docs"][j] for j in result["passage_ids"]]
        users = ["u"+c["history"][j][0] for j in result["history_ids"]]
        for order in (docs, docs[::-1]):
            # This call has no access to a draft, omitted evidence or assistant history.
            raw = sp.check_output([tool, c["question"], "", *order, *users], text=True)
            reason, decision, mask, answer = raw.rstrip("\n").split("\t")
            if c["reason"] == "incomplete":
                assert (reason, decision, answer) == ("supported", "replace", c["target"])
            else:
                assert (reason, answer) == (c["reason"], c["expected"])
            if reason == "source":
                assert decision == "defer" and int(mask) == 0
            elif users:
                assert len(users) == 1 and int(mask) == 1 << len(docs)
            else:
                assert int(mask) == (1 << len(docs))-1
        outcomes[("panel" if i < 100 else "outside", reason, result["verification"]["reason"])] += 1
    print("Prompt-only reader vs live, in both document orders:", outcomes)


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 2
    check(Path(sys.argv[1]).resolve())
