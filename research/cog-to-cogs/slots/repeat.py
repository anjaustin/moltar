"""Replay a sealed schedule on a newly built host without rewriting any lock."""
import argparse
from pathlib import Path
import tempfile
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run

p = run.p


def repeat(root, lab):
    rows = run.check(root)
    assert p.read(root / "observations.json") == run.hashes(root)
    meta = p.fingerprint(lab)
    prior = p.read(root.parent / "bedrock/freeze.json")
    assert all(meta[k] == prior[k] for k in ("model", "rev", "directory"))
    print("Matching library digests:", sum(h == prior["libraries"].get(n) for n, h in meta["libraries"].items()),
          "of", len(meta["libraries"]))
    with tempfile.TemporaryDirectory(dir=lab) as scratch:
        out = Path(scratch)
        inputs = (root / "input.txt").read_bytes().splitlines(keepends=True)
        data = p.execute([lab / "bin/cog-layers", lab / p.GEN, out / "logits.f32", out / "layers.f32"],
                         b"".join(reversed(inputs)))
        assert json.loads(data) == p.read(root / "shape.json")
        for name, size in (("logits.f32", 262144), ("layers.f32", 69632)):
            with (root / name).open("rb") as f, (out / name).open("rb") as g:
                for i in reversed(range(len(rows))):
                    f.seek(i * size)
                    row = f.read(size)
                    assert len(row) == size and row == g.read(size), (name, i)
                assert not g.read(1)
        values = p.projection(lab, meta["directory"]["offset"], out / "layers.f32", out / "logits.f32",
                              17, ["tour"] * len(rows))
        assert values[::-1] == p.read(root / "projection.json")
    assert p.fingerprint(lab) == meta
    print("PASS: reversed schedule, all 384 inputs and 25,165,824 scalar scores")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lab", type=Path)
    args = parser.parse_args()
    repeat(args.root, args.lab.resolve())
