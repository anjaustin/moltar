"""Recheck four GGUF projections, 12 routing endpoints and two residual paths."""
from pathlib import Path
import argparse
import json
import tempfile

import pathstudy as p


def subset(src, dst, width, indices):
    with src.open("rb") as f, dst.open("xb") as g:
        for i in indices:
            f.seek(width * i)
            raw = f.read(width)
            assert len(raw) == width
            g.write(raw)


def controls(root, lab, tools, tmp):
    assert p.sha(lab / p.GEN) == p.MODEL
    select = [4, 5, 20, 21]
    subset(root / "ref/layers.f32", tmp / "x", 69632, select)
    subset(root / "ref/logits.f32", tmp / "v", 262144, select)
    pairs = b"31077 3979\n" * 2 + b"8459 41749\n" * 2
    output = p.execute([tools / "projection", lab / p.GEN, str(p.directory(lab / p.GEN)["offset"]),
                        tmp / "x", tmp / "v", "4", "17"], pairs)
    assert list(map(json.loads, output.splitlines())) == [p.read(root / "projection.json")[j] for j in select]
    output = p.execute([tools / "routes", lab / p.GEN, tmp / "scores", tmp / "final", "2"], p.inputs(root))
    assert list(map(json.loads, output.splitlines())) == [dict(t, masks=2) for t in p.read(root / "positions.json")]
    for name, width in (("scores", 262144), ("final", 4096)):
        subset(root / (name + ".f32"), tmp / "ref", width, [64 * j + k for j in range(6) for k in (0, 63)])
        assert p.sha(tmp / "ref") == p.sha(tmp / name)
        (tmp / "ref").unlink()
    r = root / "residual"
    selected = [j for j, v in enumerate(p.read(r / "freeze.json")["design"]["rows"])
                if v["prefix"] in ("bus", "list00") and not v["condition"] and not v["exchange"]]
    assert len(selected) == 2
    lines = (r / "positions.txt").read_bytes().splitlines(keepends=True)
    data = b"".join(lines[j] for j in selected)
    for tool, width, scores in (("residual", 133, 33), ("late", 80, 8)):
        argv = [tools / tool, lab / p.GEN]
        if tool == "late":
            argv.extend([tmp / "residual-trace", tmp / "residual-logits"])
        argv.extend([tmp / (tool + "-trace"), tmp / (tool + "-logits")])
        assert p.execute(argv, data) == b"2\n"
        for name, size in (("trace", width * 4096), ("logits", scores * 262144)):
            subset(root / tool / (name + ".f32"), tmp / "ref", size, selected)
            assert p.sha(tmp / "ref") == p.sha(tmp / (tool + "-" + name))
            (tmp / "ref").unlink()
    print("PASS: four raw projections, 12 routing endpoints, 64 omissions, 16 downstream combinations")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lab", type=Path)
    parser.add_argument("tools", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.lab) as tmp:
        controls(args.root, args.lab, args.tools, Path(tmp))
