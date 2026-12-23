"""Check both frozen panels with the final standalone reader.

The original reader records for trial 1 use all supplied evidence. Trial
2 uses the actual prompt and separately checks omission vetoes in chat.
This does not rerun generation or regrade drafts.
"""
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reader


def trial1(tool):
    previous = HERE.parents[1]/"verification"
    cases, rows = (list(map(json.loads, (previous/f"{name}.jsonl").read_bytes().splitlines()))
                   for name in ("cases", "answers"))
    assert len(cases) == 116 and len(rows) == 232
    for i, case in enumerate(cases):
        expected = rows[2*i]["reader"]
        sources = ["d"+d for d in case["docs"]]+["u"+user for user, _ in case["history"]]
        output = sp.check_output([tool, case["question"], "", *sources], text=True)
        assert output.rstrip("\n").split("\t") == [expected["reason"], expected["decision"],
                                                  str(expected["mask"]), expected["text"]]
    print("Trial 1: all 116 reader results reproduced")


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 2
    tool = Path(sys.argv[1]).resolve()
    trial1(tool)
    reader.check(tool)
