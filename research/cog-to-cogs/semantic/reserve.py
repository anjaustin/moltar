"""Preselect DROP reports without using answer annotations to choose them."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "build/cog-to-cogs/semantic"
ZIP = "39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
Q = re.compile(r"(?:how many yards was|how long was|what was the length of|what was) the "
               r"(longest|shortest) field goal(?: of the game| in the game)?\?", re.I)
VALUE = re.compile(r"\b([0-9]{2})[- ]yard field goal\b", re.I)


def digest(data):
    return sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def save(path, obj):
    with path.open("xb") as f:
        f.write(encoded(obj))


def load(path):
    return json.loads(path.read_bytes())


def mentions(p):
    return [(len(p[:m.start(1)].encode()), int(m[1])) for m in VALUE.finditer(p)]


def change(p, rotate=False):
    numbers = [n for _, n in mentions(p)]
    it = iter(numbers[1:] + numbers[:1] if rotate else [n + 1 for n in numbers])
    return VALUE.sub(lambda m: str(next(it)) + m[0][2:], p)


def select(path):
    assert sha(path) == ZIP
    with ZipFile(path) as z:
        train, dev = [json.loads(z.read(f"drop_dataset/drop_dataset_{s}.json")) for s in ("train", "dev")]
    seen = {x["passage"] for x in list(train.values())[:300]}
    skipped = {x["passage"] for x in dev.values()}
    panels = {}
    sizes = []
    for name, data in (("train", train), ("dev", dev)):
        group = {}
        wide = []
        for key, row in data.items():
            if not key.startswith("nfl_"):
                continue
            p = row["passage"]
            vals = mentions(p)
            for qa in row["qa_pairs"]:
                q = qa["question"]
                item = (key, p, qa)
                if "field goal" in q.lower():
                    wide.append(item)
                if p in seen or (name == "train" and p in skipped) or not Q.fullmatch(q.strip()):
                    continue
                if len({n for _, n in vals}) < 2 or len(vals) != p.lower().count("field goal"):
                    continue
                group.setdefault(digest(p + "\0" + q), item)
        sizes.append(len(group))
        panels[name] = [group[h] for h in sorted(group)[:50]]
        assert len(panels[name]) == 50
    panels["wide"] = wide
    assert not ({p for _, p, _ in panels["train"]} & {p for _, p, _ in wide})
    return panels, sizes


def manifest(path):
    panels, sizes = select(path)
    def describe(key, p, qa, wide):
        return [key, qa["query_id"], digest(p), digest(encoded(qa)),
                *([] if wide else [digest(change(p)), digest(change(p, True))])]
    return dict(dataset=ZIP, eligible=sizes,
                source={k: sha(HERE / k) for k in ("reserve.py", "PLAN.md")},
                panels={g: [describe(*r, g == "wide") for r in rows] for g, rows in panels.items()})


if __name__ == "__main__":
    assert __debug__
    action, source = sys.argv[1:]
    spec = manifest(Path(source))
    file = OUT / "reserve.json"
    if action == "reserve":
        OUT.mkdir()
        save(file, spec)
    else:
        assert action == "check"
    assert load(file) == spec
    print(sha(file), spec["eligible"])
    for name, rows in spec["panels"].items():
        print(name, len(rows), "questions on", len({x[2] for x in rows}), "paragraphs")
