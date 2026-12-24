"""Certify repeating outputs in the original and train the single-offer GEN."""
from pathlib import Path
import json
import shutil
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fit import FLAGS, block, digest, load, save, sources, verify


def lock(tape, original):
    verify(tape, original)
    return dict(parent=digest(original/"sealed.json"),
                sources=sources([HERE/n for n in ("ONE.md", "period.cpp", "certificate.h", "one.py")]))


def replace(text, old, new, count=1):
    assert text.count(old) == count
    return text.replace(old, new)


def compare(original, out):
    with (original/"model.bin").open("rb") as a, (out/"model.bin").open("rb") as b:
        for i in range(2):
            depth, = struct.unpack("<I", a.read(4))
            assert depth == struct.unpack("<I", b.read(4))[0]
            if not i:
                word_depth = depth
            for stride in (8, 1, 4, 1):
                assert block(a, stride) == block(b, stride)
        assert block(a, 3) == block(b, 3)
        many, one = block(a, 3), block(b, 3)
        assert many != one
        max_bits = max((k & 63) for k in many[::3] if (k >> 18) & 1)
        assert max_bits < (word_depth+1).bit_length()
        assert block(a, 3) == block(b, 3) and not a.read(1) and not b.read(1)
    return dict(corpus_depth=word_depth, last_private_width=max_bits,
                identical=["word tree", "spelling tree", "corpus votes", "spelling votes"])


def fit(tape, original, out):
    before = lock(tape, original)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"inputs.json", before)
    shutil.copyfile(original/"types.bin", out/"types.bin")
    subprocess.run(["clang++", *FLAGS, HERE/"period.cpp", "-o", out/"period"], check=True)
    period = json.loads(subprocess.check_output([out/"period"]))
    print("Full draw period:", period, flush=True)
    body = (HERE/"fabric.cpp").read_text()
    # In the original emit loop, signal a proved periodic future before
    # the next draw. Source 4 marks failure, with the period in depth.
    instrumented = replace(body, '#include "routing.h"', '#include "routing.h"\n#include "certificate.h"')
    marker = "                Route r = row.predict(use_history);"
    instrumented = replace(instrumented, marker, marker+"""
                if (use_history) {
                    if (Word p = forced_period(row.h, m.words.bank.depth)) {
                        put(out, 4u); put(out, p); put(out, 0u);
                        break;
                    }
                }""")
    # Both the layer offer and its peer flag use this predicate.
    single = replace((HERE/"routing.h").read_text(), "d < levels", "d+1 == levels", 2)
    for name, text in (("certified.cpp", instrumented), ("single.h", single),
                       ("single.cpp", replace(body, '"routing.h"', '"single.h"'))):
        with (out/name).open("x") as f:
            f.write(text)
    for src, binary in (("certified.cpp", "certified"), ("single.cpp", "gen")):
        subprocess.run(["clang++", *FLAGS, f"-DPERIOD_PASSES={period['max_passes']}",
                        "-I", original, "-I", HERE, out/src, "-o", out/binary], check=True)
    subprocess.run([out/"gen", "train", out, tape/"train.bin"], check=True)
    assert before == lock(tape, original)
    agreement = compare(original, out)
    stats = load(out/"stats.json")
    assert digest(out/"spelling.bin") == digest(original/"spelling.bin")
    assert stats["events"] == load(original/"stats.json")["events"]
    save(out/"sealed.json", dict(inputs=before, period=period, agreement=agreement, stats=stats,
                                files={f.name: digest(f) for f in sorted(out.iterdir())}))
    print(agreement, stats, "Sealed:", digest(out/"sealed.json"))


def check(tape, original, out):
    seal = load(out/"sealed.json")
    assert seal["inputs"] == lock(tape, original)
    assert all(digest(out/n) == sha for n, sha in seal["files"].items())
    return seal


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB one.py TAPE ORIGINAL_RUN NEW_RUN")
    fit(*map(Path, sys.argv[1:]))
