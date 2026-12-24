"""Compile the switch netlists, fit on the train tape, and seal all readers."""
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent/"plasticity"
sys.path.insert(0, str(LOCAL))
from train import check_tape
from stream import ROOT, digest, load, save, sources
from switches import compile_switches, training_sources, equal, Circuit

ARMS = {"full":3, "cut":0, "sequence":1, "gap":2}
ARTIFACTS = ("fabric", "switches.h", "local.h", "circuits.json", "local/model.bin",
             "local/observed.bin", "local/prior.bin", "local/commitments.bin",
             "local/stats.json", "states.bin", "learning.json", "reports.bin")


def lock():
    return training_sources() | sources([HERE/n for n in ("PLAN.md","build.py","fabric.cpp")])


def gates():
    # Arguments to the additional circuits are Boolean wires. The two
    # 32-bit comparisons and multiplexers are the local learner's netlists.
    def conjunction(c, pins):
        z = 1
        for pin in pins:
            z = c.AND(z,pin)
        return z

    def review(c, pins):
        supported, repeated, root = pins
        return c.AND(c.NOT(supported),c.NOT(c.AND(c.NOT(repeated),root)))

    def capture(c, pins):
        external, matured, occupied, stronger = pins
        return c.AND(c.AND(external,matured),c.choose(occupied,stronger,1))

    def offer(c, pins):
        local, candidate, established = pins[:32],pins[32:64],pins[64]
        return c.select(established,candidate,local)

    for name, size, op in (("retain",4,conjunction),("review",3,review),
                           ("capture",4,capture),("offer",65,offer),
                           ("same",64,lambda c,p:equal(c,p[:32],p[32:]))):
        c = Circuit(size)
        value = op(c,c.pins)
        c.outputs = value if isinstance(value,tuple) else (value,)
        yield name,c


def compile_graph(out):
    compile_switches(out)
    # Reuse the exact input types, banks and training clock without editing
    # the archived implementation or calling its free-generation clock.
    body,sep,_ = (LOCAL/"fabric.cpp").read_bytes().partition(b"\nvoid infer(")
    assert sep
    with (out/"local.h").open("xb") as f:
        f.write(body)
    sizes = {}
    with (out/"switches.h").open("a") as f:
        for name,c in gates():
            sizes[name] = c.size()
            shape = (32,32,1) if name=="offer" else (32,32) if name=="same" else (1,)*c.inputs
            args = ", ".join(f"Word w{j}" for j in range(len(shape)))
            print(f"inline Word {name}({args}) {{",file=f)
            pins = ["0u","1u"]
            for j,width in enumerate(shape):
                pins.extend(f"((w{j} >> {b}) & 1u)" for b in range(width))
            for i,j,t in c.ops:
                pin = f"s{len(pins)}"
                print(f" const Word {pin} = {pins[i]} {'&' if t==2 else '^'} {pins[j]};",file=f)
                pins.append(pin)
            print(" return "+" | ".join(f"({pins[x]} << {j})" for j,x in enumerate(c.outputs))+";\n}",file=f)
    return sizes


def verify(tape, out):
    seal = load(out/"sealed.json")
    assert seal["sources"]==lock() and seal["tape"]==check_tape(tape)
    for n in ARTIFACTS:
        assert digest(out/n)==seal["hashes"][n]
    return seal


def fit(tape,out):
    data = check_tape(tape)
    out.mkdir(parents=True,exist_ok=False)
    (out/"local").mkdir()
    flags=["-std=c++17","-O3","-Wall","-Wextra","-Wpedantic","-Werror"]
    inputs = dict(sources=lock(),tape=data,platform=platform.platform(),flags=flags,
                  compiler=subprocess.check_output(["clang++","--version"],text=True))
    save(out/"inputs.json",inputs)
    sizes = compile_graph(out)
    subprocess.run(["clang++",*flags,"-I",out,HERE/"fabric.cpp","-o",out/"fabric"],check=True)
    elapsed = {}
    for action in ("local","learn"):
        t = perf_counter_ns()
        subprocess.run([out/"fabric",action,tape/"train.bin",out],check=True)
        elapsed[action] = perf_counter_ns()-t
    seal = dict(**inputs,gates=sizes,elapsed_ns=elapsed,
                sizes={n:(out/n).stat().st_size for n in ARTIFACTS},
                hashes={n:digest(out/n) for n in ARTIFACTS},
                local=load(out/"local/stats.json"),learning=load(out/"learning.json"))
    assert seal["learning"]["events"]==seal["local"]["events"]==data["events"]
    assert seal["local"]["rows"]==data["rows"]
    # Check the new local arm against published identities only after fitting.
    first = load(LOCAL/"results.json")["training"]["runs"]["feedback"]["hashes"]
    for n in ("model.bin","commitments.bin","observed.bin","prior.bin"):
        assert first[n]==seal["hashes"]["local/"+n]
    assert inputs["sources"]==lock()
    save(out/"sealed.json",seal)
    verify(tape,out)
    print("Frozen",digest(out/"sealed.json"),elapsed,seal["learning"],flush=True)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3:
        sys.exit("python -IB build.py TRAIN_TAPE NEW_RUN")
    fit(*map(Path,sys.argv[1:]))
