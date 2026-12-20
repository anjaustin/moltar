"""Two-tick CPU arithmetic replay and read-only analysis of a prior AIE capture.

Supply the UCI Semeion zip with --semeion. All inputs are local. No ADB.
"""

import argparse
import hashlib
import json
import lzma
import zipfile
import zlib
from collections import Counter
from itertools import accumulate, islice, product
from operator import xor
from pathlib import Path

from events import collect, require  # isort: split

import paired
import paired_audit

N = 120*90
PATCH = "75c34439308bf91fd4d093dbd0bef8a9a0068103a52450def5d8b39761503c36"
SEMEION = "f43228ae3da5ea6a3c95069d53450b86166770e3b719dcc333182128fe08d4b1"


def archived():
    """Check the subset of measured neighborhoods used by a blank switch plane."""
    paired_audit.archive()
    data = paired.DATA
    plans = json.loads((data / "predictions.json").read_bytes())["frames"]

    def measured(name):
        _, _, payload = lzma.decompress((data / (name+".xz")).read_bytes()).split(b"\n", 2)
        require(hashlib.sha256(payload).hexdigest() == plans[name]["body"], "historical frame changed")
        return payload

    body = measured("pair-00")
    cut = measured("disable-east")
    require(plans["pair-00"]["patch"] == PATCH and measured("repeat") == body, "bad repeat")
    require(cut[:-16*N] == body[:-16*N], "input or earlier map changed")
    inputs, _ = paired_audit.decode(body)
    out = body[-16*N:]
    cut = cut[-16*N:]
    hits = Counter()
    dropped = 0
    for i in range(N-120):
        if i % 120 == 0:
            continue
        triple = inputs[i], inputs[i-1], inputs[i+120]
        if set(triple) <= {128, 132}:
            a, w, s = tuple(int(v == 132) for v in triple)
            require(out[16*i+2:16*i+5] == bytes((a*s, (1-a)*s, a+s)), "capture mismatch")
            require(cut[16*i+2:16*i+5] == bytes((0, (1-a)*s, a+s)), "unexpected cut effect")
            dropped += cut[16*i+2] != out[16*i+2]
            hits[a, w, s] += 1
    require(set(hits) == set(product((0, 1), repeat=3)), "missing binary context")
    print("archived local triples, center/west/south:", dict(sorted(hits.items())), "cut pairs:", dropped)


def predict(pixels, digest):
    info, body = paired.predict("pair-00", pixels)
    require(info["patch"] == PATCH and len(body) == 1717200, "changed patch or frame size")
    digest.update(body)
    return body[-16*N:]


def contacts(mask, n):
    """An open (n+1)-square touching the actual north and east edges."""
    expected = collect(tuple(0 if mask & (1 << y) else None for y in range(n)), n)
    first = bytearray(N)
    base = 119-n
    for y in range(n):
        first[(n-y)*120+base] = 16+4*((mask >> y) & 1)
    pixels = bytes(first)+bytes([32])*N
    digest = hashlib.sha256()
    events = []
    for t in range(0, expected.ticks, 2):
        raw = predict(pixels, digest)
        for r in range(n):
            i = 16*(base+1+r)
            if raw[i+5] or raw[i+6]:
                events.append((r, t))
            if raw[i]:
                events.append((r, t+1))
        pixels = paired.wire(raw)
    bits = sum((pixels[(n-y)*120+base+x] >> 4) << (y*(n+1)+x)
               for y in range(n+1) for x in range(n+1))
    require(not any(v & 12 for v in pixels[:N]) and bits == expected.state, "bad drained state")
    require(tuple(sorted(events)) == expected.events, "incorrect address output")
    require([n+1+r-t for r, t in sorted(events)] == [y for y in reversed(range(n)) if mask >> y & 1],
            "wrong active inputs")
    print("contacts: mask, n, frames, events, body SHA-256:", hex(mask), n,
          (expected.ticks+1)//2, len(events), digest.hexdigest())


def columns(stream):
    """Pack up to 600 independent 16-bit columns with a zero guard above each.

    The first row of the source is mapped to the south end. Only transitions
    extracted from the low bit of channel 4 are supplied to the decoder.
    """
    digest = hashlib.sha256()
    frames = 0
    stream = iter(stream)
    while batch := list(islice(stream, 600)):
        frames += 1
        pixels = bytearray(N)
        starts = [120*(89-17*(i//120))+i % 120 for i in range(len(batch))]
        for origin, col in zip(starts, batch):
            require(len(col) == 16 and max(col) <= 1, "bad column")
            for y, bit in enumerate(col):
                pixels[origin-120*y] = 4*bit
        raw = predict(bytes(pixels)+bytes([32])*N, digest)
        for origin, col in zip(starts, batch):
            changes = bytearray()
            for y, (s, a) in enumerate(zip(b"\0"+col, col+b"\0")):
                i = 16*(origin-120*y)
                require(raw[i+2:i+5] == bytes((s*a, s*(1-a), s+a)), "bad edge channels")
                changes.append(raw[i+4] & 1)
            require(bytes(accumulate(changes, xor)) == col+b"\0", "failed reconstruction")
            yield bytes(changes)
    print("model frames, body bytes, SHA-256:", frames, frames*1717200, digest.hexdigest())


def all_columns():
    inputs = (bytes((x >> y) & 1 for y in range(16)) for x in range(65536))
    require(sum(1 for _ in columns(inputs)) == 65536, "missing mask")


def pack(bits):
    """Pack first pixel into high bit, with no row padding."""
    return bytes(int("".join(map(str, bits[i:i+8])), 2) for i in range(0, len(bits), 8))


def spans(edges):
    """Four bits per column count, four per start and inclusive end."""
    counts, runs = [], bytearray()
    for col in edges:
        points = [j for j, value in enumerate(col) if value]
        require(len(points) % 2 == 0, "unclosed run")
        counts.append(len(points)//2)
        for a, b in zip(points[::2], points[1::2]):
            runs.append(16*a+(b-1))
    return bytes(16*a+b for a, b in zip(counts[::2], counts[1::2]))+runs


def unpack_spans(encoded):
    restored = bytearray(256)
    p = 8
    for x in range(16):
        number = (encoded[x//2] >> (4 if x % 2 == 0 else 0)) & 15
        for _ in range(number):
            a, b = divmod(encoded[p], 16)
            p += 1
            for y in range(a, b+1):
                restored[16*y+x] = 1
    require(p == len(encoded), "extra encoded runs")
    return restored


def digits(path):
    with zipfile.ZipFile(path) as f:
        require(f.getinfo("semeion.data").file_size == 2889702, "unknown dataset size")
        data = f.read("semeion.data")
    require(hashlib.sha256(data).hexdigest() == SEMEION, "unknown Semeion data")
    table = {b"0.0000": 0, b"1.0000": 1}
    images = [bytes(table[s] for s in line.split()[:256]) for line in data.splitlines()]
    require(len(images) == 1593 and all(len(v) == 256 for v in images), "incomplete images")
    edges = columns(image[x::16] for image in images for x in range(16))
    stats = Counter()
    original, delta, runs = bytearray(), bytearray(), bytearray()
    for image in images:
        cols = list(islice(edges, 16))
        strip = bytes(cols[x][y] for y in range(16) for x in range(16))
        encoded = spans(cols)
        require(unpack_spans(encoded) == image, "span roundtrip failed")
        original.extend(pack(image))
        delta.extend(pack(strip))
        runs.extend(encoded)
        stats["images"] += 1
        stats["pixels"] += len(image)
        stats["ones"] += sum(image)
        stats["transitions_without_guard"] += sum(strip)
        stats["guard_closures"] += sum(c[16] for c in cols)
        stats["runs"] += len(encoded)-8
        stats["smaller" if len(encoded) < 32 else "larger" if len(encoded) > 32 else "equal"] += 1
    require(next(edges, None) is None, "unconsumed columns")
    print("Semeion:", dict(stats))
    print("zlib", zlib.ZLIB_RUNTIME_VERSION, "level 9; bytes before and after:")
    for name, blob in (("bitmap", original), ("transitions", delta), ("spans", runs)):
        compressed = zlib.compress(blob, 9)
        require(zlib.decompress(compressed) == blob, "zlib roundtrip failed")
        print(name, len(blob), len(compressed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semeion", type=Path, help="UCI Semeion Handwritten Digit zip file")
    parser.add_argument("--exhaustive", action="store_true", help="replay every 16-bit column")
    args = parser.parse_args()
    archived()
    contacts(0xA42D, 16)
    contacts((1 << 80)-1, 80)
    if args.exhaustive:
        all_columns()
    if args.semeion:
        digits(args.semeion)
