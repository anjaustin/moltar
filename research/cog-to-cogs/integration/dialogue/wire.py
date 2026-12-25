"""Replay the new message and wide arithmetic through explicit switch cells."""
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import HERE, build, digest, files, frozen, invoke, recorded, save
from one import replace
from pulse import Circuit


def message():
    # Inputs: does the direction matter, forward?, gate branch?, branch hit?
    c = Circuit(4)
    active, forward, coin, outcome = c.pins
    c.outputs = (c.choose(active, c.XOR(c.XOR(forward, coin), outcome), coin),)
    for pins in product((0, 1), repeat=4):
        a, f, g, hit = pins
        correct = (hit if f == g else 1-hit) if a else g
        assert c.literal(pins) == (correct,)
    statements = ["inline Word drive(Word p2, Word p3, Word p4, Word p5) {"]
    for k, (x, y, offset) in enumerate(c.ops, 6):
        op = "&" if offset == 2 else "^"
        statements.append(f"    Word p{k} = p{x} {op} p{y};")
    statements.append(f"    return p{c.outputs[0]};\n}}")
    return "\n".join(statements), c.size()


WIDE = """
Wide plus_bits(Wide x, Wide y) {
    Wide result = 0;
    Mask carry = 0;
    for (unsigned i = 0; i < 128; ++i) {
        auto v = sum_bit((x >> i) & 1, (y >> i) & 1, carry);
        result |= Wide(v[0]) << i;
        carry = v[1];
    }
    return result;
}
Wide product(Wide x, Wide y) {
    Wide result = 0;
    for (unsigned i = 0; i < 128; ++i) {
        Wide low = broadcast((y >> i) & 1);
        Wide term = (x << i) & (low | (low << 64));
        result = plus_bits(result, term);
    }
    return result;
}
bool greater_bits(Wide x, Wide y) {
    Mask winner = 0;
    for (unsigned i = 0; i < 128; ++i)
        winner = select_bit(((x ^ y) >> i) & 1, (x >> i) & 1, winner);
    return winner;
}
"""


def compile_cells(b, out, dest):
    lock = frozen(b, out)
    dest.mkdir()
    shutil.copyfile(out/"sealed.h", dest/"sealed.h")
    src = (HERE/"paths.h").read_text()
    code, size = message()
    src = src[:src.index("Wide plus_bits(")]+WIDE+code+"\n\n"+src[src.index("struct Span {"):]
    (dest/"paths.h").write_text(src)
    shutil.copyfile(HERE/"train.cpp", dest/"train.cpp")
    src = (HERE/"respond.cpp").read_text()
    src = replace(src, "|| total == s.p.mass) return coin;", "|| total == s.p.mass) return drive(0,0,coin,0);")
    src = replace(src, "return forward ? g : !g;", "return drive(1,forward,coin,g);")
    src = replace(src, "return forward ? !u : u;", "return drive(1,forward,coin,u);")
    (dest/"respond.cpp").write_text(src)
    s, g = b/"wikitext2-sets", build.parent(b)
    for name in ("train", "respond"):
        subprocess.run(["clang++", *build.FLAGS, "-I", s, "-I", s/"logic", "-I", build.SETS,
                        "-I", g/"one", "-I", g/"run", dest/(name+".cpp"), "-o", dest/name], check=True)
    checks = {}
    for task in ("wiki", "coqa"):
        folder = dest/task
        folder.mkdir()
        if task == "coqa":
            subprocess.run([dest/"train", "prepare", out/task/"external.bin", folder], check=True)
            for name in ("train.bin", "types.bin", "attention.bin", "stops.bin"):
                assert digest(folder/name) == digest(out/task/name)
        else:
            shutil.copyfile(out/task/"stops.bin", folder/"stops.bin")
        (folder/"commits.bin").symlink_to((out/task/"commits.bin").resolve())
        tape = build.tape(b) if task == "wiki" else folder
        subprocess.run([dest/"train", "broad", tape/"train.bin", folder], check=True)
        checks[task] = {}
        for name in ("cases.bin", "broad.bin"):
            sha = digest(folder/name)
            assert sha == digest(out/task/name)
            checks[task][name] = sha
    assert frozen(b, out) == lock
    save(dest/"circuits.json", dict(frozen=lock, source=digest(Path(__file__)), message=size,
                                    literal=16, matched=checks, files=files(dest)))
    print("Reproduced both partitions", checks, size)


def repeat(b, out, dest):
    lock = recorded(b, out)
    meta = build.load(dest/"circuits.json")
    assert meta["source"] == digest(Path(__file__)) and meta["frozen"] == digest(out/"frozen.json")
    assert all(digest(dest/n) == h for n, h in meta["files"].items())
    matched = {}
    for kind in ("coqa", "prompt", "handoff"):
        d = dest/(kind+"-1")
        d.mkdir()
        task = "coqa" if kind == "coqa" else "wiki"
        src = out/"free/questions.bin" if task == "coqa" else build.parent(b)/"confirmed"/(kind+".bin")
        invoke(b, out, task, src, d, seed=1, exe=dest/"respond")
        assert files(d) == files(out/"free"/d.name)
        matched[kind] = len(files(d))
    assert lock == recorded(b, out)
    save(dest/"matched.json", dict(circuits=digest(dest/"circuits.json"), observations=lock, files=matched))
    print("Matched primary recordings", matched)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB wire.py compile|repeat BUILD_ROOT RUN CHECK_DIR")
    {"compile": compile_cells, "repeat": repeat}[sys.argv[1]](*map(Path, sys.argv[2:]))
