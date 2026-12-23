"""Pre-register another pair of panels without inspecting the reports."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import holdout as h

r = h.r
OUT = r.OUT.parent/"semantic-boundary"


def select(path):
    previous = set(h.p.original(h.p.panels(path))) | set(h.p.original(h.select(path)))
    with ZipFile(path) as archive:
        train, dev = [json.loads(archive.read(f"drop_dataset/drop_dataset_{s}.json"))
                      for s in ("train", "dev")]
    previous.update(x["passage"] for x in dev.values())
    previous.update(x["passage"] for x in list(train.values())[:300])
    bags = [h.words(s) for s in previous]
    rows = []
    for key, row in sorted(train.items(), key=lambda x: (r.digest("evidence\0"+x[1]["passage"]), x[0])):
        s = row["passage"]
        if not key.startswith("nfl_") or s in previous:
            continue
        ms = r.mentions(s)
        if len({n for _, n in ms}) < 2 or len(ms) != s.lower().count("field goal"):
            continue
        qs = [q for q in row["qa_pairs"] if r.Q.fullmatch(q["question"].strip())]
        if not qs:
            continue
        bag = h.words(s)
        if all(5*len(bag & b) < 2*len(bag | b) for b in bags):
            rows.append((key, s, min(qs, key=lambda x: r.digest("question\0"+x["question"]))))
            bags.append(bag)
        if len(rows) == 100:
            break
    assert len({s for _, s, _ in rows}) == 100
    return dict(train=rows[:50], dev=rows[50:])


def manifest(path):
    return dict(dataset=r.ZIP, prior=r.sha(h.OUT/"reserve.json"),
                source={k: r.sha(HERE/k) for k in ("boundary.py", "BOUNDARY.md", "holdout.py")},
                cases=[[k, r.digest(s), r.digest(r.encoded(q))]
                       for g in select(path).values() for k, s, q in g])


if __name__ == "__main__":
    assert __debug__
    action, path = sys.argv[1:]
    cfg = manifest(Path(path))
    dest = OUT/"reserve.json"
    if action == "reserve":
        OUT.mkdir()
        r.save(dest, cfg)
    else:
        assert action == "check"
    assert r.load(dest) == cfg
    print(r.sha(dest), len(cfg["cases"]))
