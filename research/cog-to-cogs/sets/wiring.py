"""Re-execute the sealed run with explicit switches for the 64-way row selection."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import FLAGS, HERE, digest, load, parent, save, sources, tape
from verify import recordings
from one import replace
from pulse import Circuit


def cell(name):
    """One pin of a bit plane. Different rows occupy independent lanes."""
    if name == "join_bit":
        c = Circuit(2)
        a, b = c.pins
        c.outputs = (c.XOR(c.XOR(a, b), c.AND(a, b)),)
    elif name == "select_bit":
        c = Circuit(3)
        c.outputs = (c.choose(*c.pins),)
    elif name == "sum_bit":
        c = Circuit(3)
        x, y, carry = c.pins
        xy = c.XOR(x, y)
        c.outputs = c.XOR(xy, carry), c.XOR(c.AND(x, y), c.AND(carry, xy))
    else:
        raise ValueError(name)
    return c


def emit(f, name):
    c = cell(name)
    for values in product((0, 1), repeat=c.inputs):
        if name == "sum_bit":
            result = (sum(values) % 2, sum(values) // 2)
        elif name == "select_bit":
            result = (values[1] if values[0] else values[2],)
        else:
            result = (int(any(values)),)
        assert c.literal(values) == result
    kind = "array<Mask,2>" if len(c.outputs) == 2 else "Mask"
    print(f"inline {kind} {name}("+", ".join(f"Mask t{k}" for k in c.pins)+") {", file=f)
    for j, (x, y, offset) in enumerate(c.ops, c.inputs+2):
        op = "&" if offset == 2 else "^"
        print(f"    Mask t{j} = t{x} {op} t{y};", file=f)
    result = ", ".join(f"t{k}" for k in c.outputs)
    print("    return "+("{" + result + "}" if len(c.outputs) == 2 else result)+";\n}", file=f)
    return dict(**c.size(), literal_inputs=2**c.inputs)


def compile_wired(b, run, dest):
    g = parent(b)
    with (dest/"cells.h").open("x") as f:
        sizes = {k: emit(f, k) for k in ("join_bit", "select_bit", "sum_bit")}
    # Substitute only the parallel update and priority encoder. Every
    # address, clock, gate and draw elsewhere comes from the sealed source.
    src = (HERE/"sets.cpp").read_text()
    src = replace(src, "struct Potentials {", '#include "lanes.h"\nstruct Potentials {')
    src = replace(src, """            Mask x = bits[k], y = (weight & 1) ? b.lanes : 0;
            bits[k++] = x ^ y ^ carry;
            carry = (x & y) ^ (carry & (x ^ y));""",
                  """            auto sum = sum_bit(bits[k], broadcast(weight & 1) & b.lanes, carry);
            bits[k++] = sum[0];
            carry = sum[1];""")
    src = replace(src, "            if (ones) { live = ones; best |= Word(1) << (i-1); }",
                  """            Word high = any_lane(ones);
            live = select_bit(broadcast(high), ones, live);
            best |= high << (i-1);""")
    src = replace(src, "Word(__builtin_ctzll(live))", "first_lane(live)")
    with (dest/"wired.cpp").open("x") as f:
        f.write(src)
    subprocess.run(["clang++", *FLAGS, "-I", dest, "-I", HERE, "-I", run, "-I", g/"one", "-I", g/"run",
                    dest/"wired.cpp", "-o", dest/"wired"], check=True)
    return sizes


def repeat(b, run, dest):
    seal = recordings(b, run)
    dest.mkdir(exist_ok=False)
    circuits = compile_wired(b, run, dest)
    exe = dest/"wired"
    subprocess.run([exe, "learn", tape(b)/"train.bin", dest], check=True)
    for k in ("commits.bin", "sets.bin"):
        assert digest(dest/k) == digest(run/k)
    stats = load(dest/"stats.json")
    assert all(stats[k] == v for k, v in load(run/"stats.json").items() if k != "train_ns")
    print("Matched training", stats, flush=True)
    g = parent(b)
    files = load(run/"eval/recordings.json")["files"]
    names = [n for n in files if n.endswith(".bin") and not n.startswith("off-")]

    def compare(name):
        arm, suffix = name[:-4].split("-", 1)
        mode = "score" if suffix == "forced" else "free"
        src = "text" if mode == "score" else "handoff" if suffix.startswith("handoff-") else "prompt"
        seed = "1" if mode == "score" else suffix.split("-")[-1]
        output = dest/name
        trace = output.with_suffix(".trace")
        subprocess.run([exe, mode, g/"confirmed"/f"{src}.bin", g/"one", dest/"sets.bin",
                        output, trace, arm, seed], check=True)
        for f in (output, trace):
            assert digest(f) == files[f.name], f
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(compare, names))
    assert seal == recordings(b, run)
    receipt = dict(sources=sources([HERE/"wiring.py", HERE/"lanes.h", HERE.parent/"generation/pulse.py"]),
                   model=digest(run/"sealed.json"), recordings=seal, circuits=circuits,
                   matched_inference_files=2*len(names), stats=stats,
                   files={n: digest(dest/n) for n in ("cells.h", "wired.cpp", "wired", "commits.bin", "sets.bin")})
    save(dest/"verification.json", receipt)
    print("Matched", receipt["matched_inference_files"], "files", digest(dest/"verification.json"))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB wiring.py BUILD_ROOT RUN NEW_REPLAY_DIR")
    repeat(*map(Path, sys.argv[1:]))
