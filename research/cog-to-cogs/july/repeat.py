"""Reverse all recorded July calls and positions, comparing each to its original."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transfer as t

p = t.p


def natural(root, lab, tools, rows):
    for i in reversed(range(len(rows))):
        c = rows[i]
        saved = p.read(root / f"{i}.json")
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            raw = p.execute([tools / "cog-distinction", lab / p.GEN, c["question"], *c["docs"], tmp, str(i % 2)])
            observed = list(map(json.loads, raw.splitlines()))
            assert len(observed) == len(saved) == 2
            for a, b in zip(observed, saved):
                for key in ("native_ns", "scan_ns"):
                    assert (a.pop(key) > 0) == (b.pop(key) > 0)
                a["snapshot"] = (Path(tmp) / f"{a['inspect']}.v3").read_bytes().hex()
                assert a == b, i
    print("PASS:", len(rows), "paired natural turns in reverse order", flush=True)


def matched(root, lab, tools, offset):
    lines = (root / "input.txt").read_bytes().splitlines(keepends=True)
    assert len(lines) == 144
    with tempfile.TemporaryDirectory(dir=lab) as tmp:
        logits = Path(tmp) / "logits.f32"
        layers = Path(tmp) / "layers.f32"
        shape = p.execute([tools / "cog-layers", lab / p.GEN, logits, layers], b"".join(reversed(lines)))
        assert json.loads(shape) == p.read(root / "shape.json")
        for file, width in ((logits, 4 * 65536), (layers, 4 * 17 * 1024)):
            with (root / file.name).open("rb") as old, file.open("rb") as new:
                assert old.seek(0, 2) == len(lines) * width
                for j in reversed(range(len(lines))):
                    old.seek(j * width)
                    assert new.read(width) == old.read(width), (file.name, j)
                assert not new.read(1)
        result = p.execute([tools / "projection", lab / p.GEN, str(offset), layers, logits, str(len(lines)), "17"],
                           b"1919 17137\n" * len(lines))
        assert list(map(json.loads, result.splitlines())) == p.read(root / "projection.json")[::-1]
    print("PASS:", len(lines), "reverse-order activation, vocabulary and scalar records")


def repeat(root, lab, tools):
    rows = t.check(root)
    assert p.read(root / "observations.json") == t.hashes(root, True)
    prior = p.read(root.parent / "bedrock/freeze.json")
    build = p.fingerprint(lab)
    assert all(prior[k] == build[k] for k in ("model", "rev", "directory"))
    print("Matching runtime libraries:", sum(prior["libraries"].get(k) == v for k, v in build["libraries"].items()),
          "of", len(build["libraries"]), flush=True)
    programs = {n: p.sha(tools / n) for n in ("cog-distinction", "cog-layers", "projection")}
    natural(root, lab, tools, rows)
    matched(root, lab, tools, build["directory"]["offset"])
    assert p.fingerprint(lab) == build
    assert all(p.sha(tools / n) == digest for n, digest in programs.items())
    assert p.read(root / "observations.json") == t.hashes(root, True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lab", type=Path)
    parser.add_argument("--tools", type=Path)
    args = parser.parse_args()
    repeat(args.root.resolve(), args.lab.resolve(), (args.tools or args.lab / "bin").resolve())
