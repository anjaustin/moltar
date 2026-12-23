"""Reserve a format sample before seeing its texts. No labels or predictions."""
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
S = HERE.parent
sys.path.insert(0, str(S))
import reserve as r

OUT = r.OUT.parent / "semantic-identity"


def data(path):
    assert r.sha(path) == r.ZIP
    assert r.sha(S/"ledger.jsonl") == "92d1c67563f3b65787f7f497e6557ca7db7acdf8bc3ef5d933c982cf73bcd991"
    records = [json.loads(line) for line in (S/"ledger.jsonl").read_bytes().splitlines()]
    with ZipFile(path) as z:
        train, dev = [json.loads(z.read(f"drop_dataset/drop_dataset_{split}.json"))
                      for split in ("train", "dev")]
    skip = {row["passage"] for row in list(train.values())[:300] + list(dev.values())}
    seen = {x["source"] for x in records}
    selected = {}
    for k, row in train.items():
        text = row["passage"]
        if k.startswith("nfl_") and text not in skip and r.digest(text) not in seen:
            if "field goal" in text.lower() and re.search(r"\b\d{2}(?:-yard| yd) FG\b", text):
                selected[k] = text
    return train, dev, records, selected


def manifest(selected):
    return dict(corpus=r.ZIP, ledger=r.sha(S/"ledger.jsonl"),
                files={k:r.sha(HERE/k) for k in ("reservation.py", "PLAN.md")},
                reports={k:r.digest(v) for k,v in selected.items()})


if __name__ == "__main__":
    assert __debug__
    action, path = sys.argv[1:]
    reports = data(Path(path))[-1]
    dest = OUT/"reserve.json"
    if action == "reserve":
        OUT.mkdir()
        r.save(dest, manifest(reports))
    else:
        assert action == "check"
    assert r.load(dest) == manifest(reports)
    print(len(reports), "records,", len(set(reports.values())), "passages,", r.sha(dest))
