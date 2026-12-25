"""Rebuild the signed vote operations two ways and compare complete byte streams."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import FIRST, aligned, compile_source
from learn_direct import ARMS, HERE, check, digest, files, fit, load, record, save, sealed

CELLS = """Key sum(Key x, Key y) {
    Key result = 0, carry = 0;
    for (unsigned i = 0; i < 64; ++i) {
        auto v = sum_bit((x >> i) & 1, (y >> i) & 1, carry);
        result |= v[0] << i;
        carry = v[1];
    }
    return result;
}
bool better(Key x, Key y) {
    Key winner = 0;
    // The last differing bit wins. Complement the sign at the last site.
    for (unsigned i = 0; i < 64; ++i)
        winner = select_bit(((x ^ y) >> i) & 1, ((x >> i) & 1) ^ (i == 63), winner);
    return winner;
}
"""


def corrected(b, prior, run):
    lock = check(b, prior, run)
    change = load(run/"change.json")
    assert load(run/"trained.json")["change"] == change
    assert digest(HERE/"results.json") == FIRST == change["original"]
    assert digest(HERE/"align.py") == change["transform"]
    source = run/"train/aligned.cpp"
    assert digest(source) == change["source"] and source.read_text() == aligned()
    return lock


def reproduce(b, prior, run, dest, backend):
    trained = corrected(b, prior, run)
    dest.mkdir()
    (dest/"aligned.cpp").write_text(aligned())
    flags = []
    if backend == "cells":
        raw = (HERE/"votes.h").read_text()
        src = raw[:raw.index("Key sum(")]+CELLS+raw[raw.index("Key pin("):]
        (dest/"features.h").write_bytes((HERE/"features.h").read_bytes())
        (dest/"votes.h").write_text(src)
    elif backend == "arithmetic":
        flags.append("-DARITHMETIC_REPLAY")
    else:
        raise ValueError(backend)
    exe = dest/"reader"
    compile_source(b, prior, dest/"aligned.cpp", exe, flags)
    t, f = dest/"train", dest/"free"
    t.mkdir()
    f.mkdir()
    fit(exe, run/"train", t)
    train = files(t)
    assert len(train) == 6 and all(digest(run/"train"/k) == v for k, v in train.items())
    lock = sealed(b, prior, run)
    record(exe, t, run/"free/questions.tape", f)
    generated = files(f)
    assert set(generated) == {k+".bin" for k in ARMS}
    assert all(digest(run/"free"/k) == v for k, v in generated.items())
    assert trained == corrected(b, prior, run) and lock == sealed(b, prior, run)
    save(dest/"matched.json", dict(trained=trained, commitments=lock, backend=backend,
        source=digest(HERE/"reproduce_direct.py"), files=files(dest)))
    print(backend, "byte identical:", len(train), "training files,", len(generated), "reply files")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 6:
        sys.exit("python -IB reproduce_direct.py arithmetic|cells BUILD_ROOT PRIOR RUN NEW_DIR")
    reproduce(*map(Path, sys.argv[2:]), sys.argv[1])
