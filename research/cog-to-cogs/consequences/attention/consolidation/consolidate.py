"""Train only the binding comparison under the second write schedule."""
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter_ns

HERE=Path(__file__).resolve().parent
ATTENTION=HERE.parent
sys.path.insert(0,str(ATTENTION))
from fit import verify as previous
from stream import digest, load, save, sources

FILES=("selector.h","clock","selected.bin","credit.bin","training.json","attention")


def lock(base,first):
    frozen=previous(base,first/"run")
    return dict(parent=digest(first/"run/sealed.json"),base=frozen["inputs"]["parent"],
                sources=sources([HERE/n for n in ("PLAN.md","clock.cpp","consolidate.py")]),
                flags=frozen["flags"],compiler=frozen["inputs"]["compiler"])


def verify(base,first,run):
    sealed=load(run/"sealed.json")
    assert lock(base,first)==sealed["inputs"]
    assert all(digest(run/n)==sealed["hashes"][n] for n in FILES)
    assert digest(first/"run/attention")==sealed["hashes"]["attention"]
    return sealed


def fit(base,first,run):
    before=lock(base,first)
    run.mkdir(parents=True,exist_ok=False)
    save(run/"inputs.json",before)
    prefix,sep,_=(ATTENTION/"attention.cpp").read_bytes().partition(b"\nvoid train_attention(")
    assert sep
    with (run/"selector.h").open("xb") as f:
        f.write(prefix+b"\n} // namespace attention\n")
    subprocess.run(["clang++",*before["flags"],"-I",run,"-I",first/"run","-I",base/"run",
                    HERE/"clock.cpp","-o",run/"clock"],check=True)
    start=perf_counter_ns()
    subprocess.run([run/"clock",base/"tape/train.bin",first/"run",run],check=True)
    elapsed=perf_counter_ns()-start
    shutil.copy2(first/"run/attention",run/"attention")
    stats=load(run/"training.json")
    assert stats["events"]==load(base/"tape/prepared.json")["events"]
    assert stats["events"]*4==(run/"selected.bin").stat().st_size
    save(run/"sealed.json",dict(inputs=before,training=stats,elapsed_ns=elapsed,
                               hashes={n:digest(run/n) for n in FILES}))
    verify(base,first,run)
    print(digest(run/"sealed.json"),stats,elapsed)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=4:
        sys.exit("python -IB consolidate.py CONSEQUENCES ATTENTION NEW_RUN")
    fit(*map(Path,sys.argv[1:]))
