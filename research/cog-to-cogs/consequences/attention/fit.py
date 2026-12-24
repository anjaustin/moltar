"""Train the common decision circuit from commitments, never validation."""
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
import build
from stream import digest, load, save, sources
from switches import Circuit

ARMS={"learned":7,"cut":0,"no_match":6,"no_gap":5,"no_binding":3,"unconditional":15}
OUTPUTS=("attention","network.h","choices.bin","credit.bin","training.json")


def inputs(base):
    previous=build.verify(base/"tape",base/"run")
    return dict(parent=digest(base/"run/sealed.json"),events=previous["tape"]["events"],
                sources=sources([HERE/n for n in ("PLAN.md","fit.py","attention.cpp")]),
                compiler=subprocess.check_output(["clang++","--version"],text=True))


def gates():
    # Encode the width of a counter directly in switching pairs.
    c=Circuit(32)
    result=(0,)*6
    for i,pin in enumerate(c.pins,1):
        result=c.select(pin,tuple((i>>b)&1 for b in range(6)),result)
    c.outputs=result
    yield "width",c
    # A preference must survive one opposing observation. If neither
    # specific preference survives, the broader board gets the decision.
    c=Circuit(5)
    enabled,always,specific_for,specific_against,broad_for=c.pins
    take=c.choose(specific_against,0,c.choose(specific_for,1,broad_for))
    c.outputs=(c.AND(enabled,c.choose(always,1,take)),)
    yield "admit",c
    c=Circuit(4)
    valid,occupied,greater,equal=c.pins
    c.outputs=(c.AND(valid,c.choose(occupied,c.choose(greater,1,equal),1)),)
    yield "replace_binding",c


def compile_header(run,out):
    # Tap the existing count write to measure visits, including replayed
    # evidence on the clock that creates a new observation address.
    body=(run/"local.h").read_text()
    line="    void count(Word id, Word y, Word time) {"
    assert body.count(line)==1
    body=body.replace(line,"    vector<Word> totals{0};\n"+line+"""
        if (totals.size()<=id) totals.resize(id+1);
        totals[id]=increment(totals[id]);""")
    parent,sep,_=(PARENT/"fabric.cpp").read_text().partition("\nvoid read(")
    assert sep and parent.count('#include "local.h"')==1
    parent=parent.replace('#include "local.h"',body)
    sizes={}
    with (out/"network.h").open("x") as f:
        print(parent,"\n} // namespace delayed",file=f)
        for name,c in gates():
            sizes[name]=c.size()
            if name=="width":
                args="Word count"
                pins=[f"((count >> {j}) & 1u)" for j in range(32)]
            else:
                pins=[f"b{j}" for j in range(c.inputs)]
                args=", ".join("Word "+p for p in pins)
            pins=["0u","1u",*pins]
            print(f"inline Word {name}({args}) {{",file=f)
            for i,j,t in c.ops:
                k=f"p{len(pins)}"
                print(f" const Word {k}={pins[i]} {'&' if t==2 else '^'} {pins[j]};",file=f)
                pins.append(k)
            print(" return "+" | ".join(f"({pins[x]} << {j})" for j,x in enumerate(c.outputs))+";\n}",file=f)
    return sizes


def verify(base,out):
    receipt=load(out/"sealed.json")
    assert receipt["inputs"]==inputs(base)
    assert all(receipt["hashes"][n]==digest(out/n) for n in OUTPUTS)
    return receipt


def fit(base,out):
    before=inputs(base)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"lock.json",before)
    run=base/"run"
    sizes=compile_header(run,out)
    flags=["-O3","-std=c++17","-Wall","-Wextra","-Wpedantic","-Werror"]
    subprocess.run(["clang++",*flags,"-I",out,"-I",run,HERE/"attention.cpp","-o",out/"attention"],check=True)
    start=perf_counter_ns()
    subprocess.run([out/"attention","train",run,out,base/"tape/train.bin"],check=True)
    elapsed=perf_counter_ns()-start
    assert inputs(base)==before
    stats=load(out/"training.json")
    assert stats["events"]==before["events"]
    assert stats["online_local"]==load(run/"local/stats.json")["online_hits"]
    frozen=dict(inputs=before,gates=sizes,elapsed_ns=elapsed,training=stats,flags=flags,
                hashes={n:digest(out/n) for n in OUTPUTS},sizes={n:(out/n).stat().st_size for n in OUTPUTS})
    save(out/"sealed.json",frozen)
    verify(base,out)
    print("Frozen",digest(out/"sealed.json"),stats,elapsed)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3:
        sys.exit("python -IB fit.py CONSEQUENCES NEW_RUN")
    fit(*map(Path,sys.argv[1:]))
