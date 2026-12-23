"""Read the phone measurements separately from the collector."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[3]/"build/cog-to-cogs/coverage-threads"
TABLE = HERE/"elapsed.tsv"
KEYS = ("case", "threads", "arm", "tokens", "first", "complete", "native", "retrieve", "writes", "residual")


def extract():
    assert sha256((RAW/"records.lock").read_bytes()).hexdigest() == "b53589931b7d4ebd78b17b1d349f17312bfb3d0f7e5a9b97d25569a6555be079"
    for name, digest in json.loads((RAW/"records.lock").read_bytes()).items():
        assert sha256((RAW/name).read_bytes()).hexdigest() == digest
    for c in json.loads((RAW/"freeze.json").read_bytes())["panel"]:
        for arm in (["shadow", "json"] if c["extra"] else ["stream"]):
            row = json.loads((RAW/f"phone/{c['i']}-{arm}.json").read_bytes())
            t = row["trace"]
            outside = row["complete_ns"]-t["native_ns"]+t["write_ns"]
            yield [c["original"], c["threads"], arm, len(t["ids"])-1,
                   0 if arm == "json" else row["first_text_ns"], row["complete_ns"], t["native_ns"],
                   t["retrieve_ns"], t["write_ns"], outside]


def check(rows):
    values = {(i, n, arm): r for i, n, arm, *r in rows}
    assert len(rows) == len(values) == 44
    earlier = list(map(json.loads, (HERE.parent/"answers.jsonl").read_bytes().splitlines()))
    for (i, n, arm), (tokens, first, done, native, retrieve, writes, residual) in values.items():
        assert tokens == len(earlier[i]["phone"]["ids"])-1
        assert 0 < retrieve <= native <= done and 0 <= writes <= native-retrieve
        assert (first == writes == 0) if arm == "json" else (0 < first <= done and writes > 0)
        assert residual == done-native+writes
    detail = (0, 3, 18, 25)
    for n, arm, ids in ((2, "stream", range(32)), (2, "stream", detail), (3, "stream", detail),
                        (2, "shadow", detail), (2, "json", detail)):
        columns = zip(*(values[i, n, arm] for i in ids))
        print(n, arm, len(ids), dict(zip(KEYS[3:], map(median, columns))))
    for n, arm in ((3, "stream"), (2, "shadow")):
        diff = [[a-b for a, b in zip(values[i, 2, "stream"], values[i, n, arm])] for i in detail]
        print("two-thread strict minus", n, arm, dict(zip(KEYS[3:], map(median, zip(*diff)))))
    history = [values[i, 2, "stream"][2]-earlier[i]["phone"]["complete"] for i in range(32)]
    print("32 historical completion differences, ns: median", median(history),
          "two threads earlier", sum(t < 0 for t in history))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["raw"], ["write"])
    if sys.argv[1:] == ["write"]:
        data = list(extract())
        check(data)
        with TABLE.open("x", newline="") as f:
            csv.writer(f, delimiter="\t", lineterminator="\n").writerows([KEYS, *data])
    else:
        assert sha256(TABLE.read_bytes()).hexdigest() == "81577a7dc7102225f18389048b400e1c2c7191a03f4d6132be78fd5f6ea2c525"
        with TABLE.open() as f:
            reader = csv.reader(f, delimiter="\t")
            assert tuple(next(reader)) == KEYS
            data = [[int(i), int(n), arm, *map(int, fields)] for i, n, arm, *fields in reader]
        if sys.argv[1:]:
            assert data == list(extract())
        check(data)
