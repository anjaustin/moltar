"""Independent checks of the one-slot interventions; needs the parent evidence."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import shutil
import sys
import zipfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ROOT = BASE / "build/cog-to-cogs/slots"
OLD = ROOT.parent / "bedrock"
sys.path.insert(0, str(HERE.parent / "bedrock"))
import recount as r


def compare(rows, summary):
    contexts = {(tuple(t["bits"]), t["odd"], t["x"], t["y"]): t for t in rows}
    assert len(contexts) == 384
    sources = {"Welsh", "English"}
    other = {"French", "German"}
    for field, values in (("old", sources), ("neither", other)):
        sub = [x for x in rows if {x["x"], x["y"]} == values]
        assert len(sub) == 64
        assert summary[field] == dict(n=64, winners=dict(Counter(x["winner"] for x in sub)),
                                      first=sum(x["x"] == x["winner"] for x in sub),
                                      second=sum(x["y"] == x["winner"] for x in sub))
    for key, new, side in product("xy", other, ("retained_first", "retained_second")):
        counts, wins = Counter(), Counter()
        for original in rows:
            if {original["x"], original["y"]} != sources:
                continue
            retained = original["y" if key == "x" else "x"]
            c = r.load(OLD / f"binding/{original['case']}.json")[0]
            passage = bytes.fromhex(c["prompt_hex"]).decode().split("Context:\n")[1].split("\n\n")[0]
            if (passage.index(retained) < passage.index(original[key])) != (side == "retained_first"):
                continue
            modified = dict(original)
            modified[key] = new
            current = contexts[tuple(original["bits"]), original["odd"], modified["x"], modified["y"]]
            wins[current["winner"]] += 1
            counts["inserted"] += current["winner"] == new
            counts["original"] += current["winner"] == original["x"]
            difference = lambda name: current["scores"][name] - original["scores"][name]
            counts["up"] += difference(new) > 0
            counts["gap_up"] += difference(new) > difference(original["x"])
        assert sum(wins.values()) == 32
        assert summary[key + "_" + new][side] == dict(winners=dict(wins), **counts)
    for field, axis in enumerate(("date", "assignment", "listing", "passages", "prior_parity")):
        groups = {}
        for row in rows:
            key = row["bits"] + [row["odd"], row["x"], row["y"]]
            key.pop(field)
            groups.setdefault(tuple(key), []).append(row["winner"])
        assert len(groups) == 192 and all(len(t) == 2 for t in groups.values())
        assert sum(a != b for a, b in groups.values()) == summary[axis]


def verify():
    assert r.digest(ROOT / "freeze.json") == "a9480cdd3d9b2d71fbbf21b09b84bf536d865522fb7ee11aae0261bf5e160563"
    assert r.digest(ROOT / "observations.json") == "7dfa702bfa906dd3f821834f02271bbfca563947fc42c589d268251c4e47f109"
    assert r.digest(ROOT / "results.json") == "7f06613f721010cafc6ec6eb930efba221d21cc96b55ed37c953c5ee83d28a98"
    lock = r.load(ROOT / "freeze.json")
    assert lock["runtime"] == r.digest(OLD / "freeze.json")
    r.exact(HERE, lock["sources"])
    r.exact(ROOT, r.load(ROOT / "observations.json"))
    assert r.digest(ROOT / "input.txt") == lock["payload"]
    assert r.digest(OLD / "binding/observations.json") == "a63ab7faf9c20620e4a9bb9ae16786ad2f61d8cd78761e6043958f825876aaa1"
    r.exact(OLD / "binding", r.load(OLD / "binding/observations.json"))
    assert r.digest(HERE / "slots.jsonl") == r.digest(ROOT / "slots.jsonl") == \
        "df21555141fe3b3f3f3544e5f5c0e46c27c18a44315f1632b39fe1eeacb34266"
    summary = r.load(ROOT / "results.json")
    rows = list(map(json.loads, (ROOT / "slots.jsonl").read_bytes().splitlines()))
    lines = (ROOT / "input.txt").read_text().splitlines()
    old = r.load(OLD / "binding/freeze.json")
    vocabulary = {"Welsh": 31077, "English": 3979, "French": 5271, "German": 5458}
    inverse = {v: k for k, v in vocabulary.items()}
    scalars = r.load(ROOT / "projection.json")
    assert r.aggregate(scalars) == summary["projection"]
    assert len(lines) == len(rows) == len(lock["rows"]) == len(scalars) == 384
    assert r.load(ROOT / "shape.json") == dict(width=1024, layers=16, vocab=65536, rows=384)
    seen = Counter()
    with (ROOT / "logits.f32").open("rb") as f, (ROOT / "layers.f32").open("rb") as g, \
            (OLD / "binding/logits.f32").open("rb") as h, (OLD / "binding/layers.f32").open("rb") as l:
        for meta, row, line, scalar in zip(lock["rows"], rows, lines, scalars):
            assert all(row[k] == v for k, v in meta.items())
            prompt = r.load(OLD / f"binding/{row['case']}.json")[0]["prompt"]
            assert row["bits"] == old["inputs"][row["case"]]["bits"]
            assert row["x"] != row["y"] and row["odd"] in (0, 1)
            prefix = list(old["prefixes"]["list00"])
            if row["odd"]:
                prefix[6], prefix[11] = prefix[11], prefix[6]
            prefix[4], prefix[9] = vocabulary[row["x"]], vocabulary[row["y"]]
            assert list(map(int, line.split())) == [102, 19] + prompt + prefix
            seen[row["case"]] += 1
            raw, logits = r.vocab(f)
            layers = g.read(69632)
            assert len(layers) == 69632
            r.check_scalar(scalar, logits, (31077, 3979))
            control = row["control"]
            assert (control is not None) == ({row["x"], row["y"]} == {"Welsh", "English"})
            if control is not None:
                j, tag = old["order"][control]
                assert j == row["case"] and prefix == old["prefixes"][tag]
                h.seek(len(raw) * control)
                l.seek(len(layers) * control)
                assert raw == h.read(len(raw)) and layers == l.read(len(layers))
            # Python's sort is stable, so tied scores retain increasing ID order.
            order = sorted(range(65536), key=logits.__getitem__, reverse=True)
            first, second = order[:2]
            assert row["id"] == first and row["winner"] == inverse.get(first, str(first))
            assert row["lead"] == logits[first] - logits[second]
            assert row["scores"] == {k: logits[v] for k, v in vocabulary.items()}
            assert row["ranks"] == {k: 1 + order.index(v) for k, v in vocabulary.items()}
        assert f.read() == g.read() == b""
    assert len(seen) == 16 and set(seen.values()) == {24}
    compare(rows, summary)
    print("PASS: 384 full rankings, 64 historical controls, 256 single-slot changes, 64 two-new-name cases")


def files():
    return {str(f.relative_to(BASE)): r.digest(f) for directory in (ROOT, HERE) for f in sorted(directory.iterdir())
            if f.is_file() and not f.is_symlink() and f.suffix in (".py", ".md", ".f32", ".json", ".jsonl", ".txt")}


def archive(path):
    items = files()
    prefix = "moltar-bedrock/"
    with zipfile.ZipFile(path, "x") as z:
        for name in ["slots-inventory.json"] + sorted(items):
            info = zipfile.ZipInfo(prefix + name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            if name == "slots-inventory.json":
                z.writestr(info, json.dumps(items, sort_keys=True, indent=2) + "\n")
            else:
                with (BASE / name).open("rb") as f, z.open(info, "w") as g:
                    shutil.copyfileobj(f, g, 1 << 20)
    with path.with_suffix(".zip.sha256").open("x") as f:
        f.write(r.digest(path) + "  " + path.name + "\n")
    print(len(items) + 1, "entries;", path.stat().st_size, "bytes;", r.digest(path))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if (BASE / "slots-inventory.json").exists():
        assert files() == r.load(BASE / "slots-inventory.json")
    verify()
    if args.archive:
        archive(args.archive)
