"""Integrity checks shared by the two frozen bsuite experiments.

The live runners remain frozen. These pins are from 01a512b and the original
local recordings. A fresh run may use another zlib encoder, so compare the
uncompressed bytes and require exactly one complete stream per file.
"""
from hashlib import sha256
import json
from pathlib import Path
import zlib

if not __debug__:
    raise RuntimeError("The evidence checks require Python assertions; remove -O/-OO")

REV = "028dede719da6a4872acf87ed13df5ade7dfd98f"
PINS = {
    "memory_len": {
        "inputs.sha256": "8c469e088b115c59382f5d941b951e2d087ced1147bb8e7800e498824e90d739",
        "results.json": "26f359dbb4059b753d8eb461f99f71cb2f3d8d7e6e5e2fc5b28cf1c79c157b60",
        "cues.txt": "273bb3856867ebb740272d30369eb69991d22b0e68b0da36e249c0056cf13fee",
    },
    "deep_sea": {
        "inputs.sha256": "fd7de6a628b74ac25a6f20fdfdef6bf694a7ec658c75f01d82bc4204732c6eb7",
        "results.json": "45d52ea64946f4610569a67fa8c109232fb575c9f510c32823bdd02984af2cc6",
        "mapping.txt": "82ffd0deb1c70862d7a54c1f0dd66aeb0371a953f5e9a95faffe2d90861dcfda",
    },
}
CSV_DIGESTS = {
    "memory_len": "8a0dd200efb69611dc1ff9e27da3ca1aee8d4cb9016824290f2e0ad0d50ca250",
    "deep_sea": "bc305bc70ff115fe444c33659844a611e85b04fde40a9512977ca3a6116c652d",
}


def manifest(root, files):
    return "".join(f"{sha256((root / f).read_bytes()).hexdigest()}  {f.as_posix()}\n"
                   for f in sorted(files)).encode()


def check_directory(raw, here, data):
    name = here.name
    key = "length" if name == "memory_len" else "size"
    fixed = {Path("results.json")}
    if name == "memory_len":
        fixed.add(Path("cues.txt"))
    csvs, traces = set(), set()
    for mode, arm in data["arms"].items():
        for index, row in enumerate(arm["rows"]):
            csvs.add(Path(mode, "csv", f"bsuite_id_-_{name}-{index}.csv"))
            traces.add(Path(mode, f"{row[key]}.zlib"))
    for pair in data.get("single_message", ()):
        if not pair.get("absent"):
            traces.add(Path("linked", f"{pair['size']}-block.zlib"))
    expected = fixed | csvs | traces
    found = set()
    for path in raw.rglob("*"):
        f = path.relative_to(raw)
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {f}")
        if path.is_dir():
            continue
        if f.parts[0] in data["arms"] and (f.parts[1:] == ("load.log",) or
                                         f.parts[1:2] == ("mpl",)):
            continue  # Upstream loader output and plotting cache.
        if f.as_posix() != "SHA256SUMS":
            found.add(f)
    if found != expected:
        raise ValueError(f"Evidence file set mismatch: {sorted(found ^ expected)[:5]}")
    for f in fixed:
        if (raw / f).read_bytes() != (here / f).read_bytes():
            raise ValueError(f"Run disagrees with the published {f}")
    if sha256(manifest(raw, csvs)).hexdigest() != CSV_DIGESTS[name]:
        raise ValueError("CSV files differ from the original sweep")
    sums = raw / "SHA256SUMS"
    if sums.exists() and sums.read_bytes() != manifest(raw, expected):
        raise ValueError("Local evidence manifest disagrees with its files")


def checked_results(here, raw=None):
    for name, digest in PINS[here.name].items():
        if sha256((here / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Published {name} changed")
    for line in (here / "inputs.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        if sha256((here / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen input changed: {name}")
    data = json.loads((here / "results.json").read_bytes())
    assert data["bsuite"] == REV and data["inputs_sha256"] == PINS[here.name]["inputs.sha256"]
    if raw is not None:
        check_directory(raw, here, data)
    return data


def read_trace(path, length, digest):
    decoder = zlib.decompressobj()
    trace = decoder.decompress(path.read_bytes(), length+1)
    if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or
            len(trace) != length or sha256(trace).hexdigest() != digest):
        raise ValueError(f"Wrong trace digest, length or stream framing: {path}")
    return trace
