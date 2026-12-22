"""Verify the same recorded inputs on a fresh build, in reverse order."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study

p = study.p


def repeat(root, lab, tools, all_days):
    meta = study.check(root)
    assert p.read(root / "observations.json") == study.hashes(root, True)
    prior = p.read(root.parent / "bedrock/freeze.json")
    build = p.fingerprint(lab)
    assert all(prior[k] == build[k] for k in ("model", "rev", "directory"))
    print("Matching runtime libraries:", sum(prior["libraries"].get(k) == v for k, v in build["libraries"].items()),
          "of", len(build["libraries"]))
    executables = {n: p.sha(tools / n) for n in ("cog-distinction", "cog-layers", "projection")}
    days = range(1, 31) if all_days else (1, 2, 14, 15, 29, 30)
    cases = [i for i, c in enumerate(meta["rows"]) if c["day"] in days][::-1]
    indices = [j for j, v in enumerate(meta["order"]) if v["i"] in cases][::-1]
    assert len(cases) == len(days) * 12 and len(indices) == len(days) * 16
    for i in cases:
        c = meta["rows"][i]
        expected = p.read(root / f"{i}.json")
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            raw = p.execute([tools / "cog-distinction", lab / p.GEN, c["question"], *c["docs"], tmp, str(i % 2)])
            current = list(map(json.loads, raw.splitlines()))
            assert len(current) == len(expected) == 2
            for new, old in zip(current, expected):
                new["snapshot"] = (Path(tmp) / f"{new['inspect']}.v3").read_bytes().hex()
                for key in ("native_ns", "scan_ns"):
                    assert (new.pop(key) > 0) == (old.pop(key) > 0)
                assert new == old, i
    lines = (root / "input.txt").read_bytes().splitlines(keepends=True)
    with tempfile.TemporaryDirectory(dir=lab) as tmp:
        dest = Path(tmp)
        logits, layers = dest / "logits.f32", dest / "layers.f32"
        shape = p.execute([tools / "cog-layers", lab / p.GEN, logits, layers], b"".join(lines[j] for j in indices))
        assert json.loads(shape) == dict(p.read(root / "shape.json"), rows=len(indices))
        for file, width in ((logits, 262144), (layers, 69632)):
            with (root / file.name).open("rb") as f, file.open("rb") as g:
                for j in indices:
                    f.seek(j * width)
                    data = f.read(width)
                    assert len(data) == width and g.read(width) == data, (file.name, j)
                assert not g.read(1)
        options = "".join("%d %d\n" % study.pair(meta["order"][j]["tag"]) for j in indices)
        output = p.execute([tools / "projection", lab / p.GEN, str(build["directory"]["offset"]),
                            layers, logits, str(len(indices)), "17"], options.encode())
        old = p.read(root / "projection.json")
        assert list(map(json.loads, output.splitlines())) == [old[j] for j in indices]
    assert p.fingerprint(lab) == build
    assert all(p.sha(tools / n) == digest for n, digest in executables.items())
    print("PASS: reverse order,", len(cases), "natural pairs and", len(indices), "full projections")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lab", type=Path)
    parser.add_argument("--tools", type=Path)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    repeat(args.root.resolve(), args.lab.resolve(), (args.tools or args.lab / "bin").resolve(), args.all)
