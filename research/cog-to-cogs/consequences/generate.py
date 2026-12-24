"""Generate from a sealed model; optionally display each proposal and its source."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import (ARMS, DECISION, CHOICE, LOCAL_CHOICE, CONTACT, AGE, PATH,
                   LENGTH, EXTERNAL, GAP, SOURCE, SUGGESTED, original, run_reader)
from stream import load, write
from build import verify


def generate(base, arm, prompt, explain):
    run,tape=base/"run",base/"tape"
    sealed=verify(tape,run)
    sep=bytes.fromhex(sealed["tape"]["separator"])
    words=[None]+[s.encode() for s in load(tape/"vocab.json")[1:]]
    vocab={s:i for i,s in enumerate(words)}
    def show(x):
        return words[x].decode() if x>0 else "<END>" if x==0 else None
    with TemporaryDirectory(dir=base) as root:
        source,result=Path(root)/"prompt",Path(root)/"output"
        with source.open("xb") as f:
            write(f,(*original.ids(prompt.encode(),vocab,sep),0))
        run_reader(run,"free",source,result,arm)
        with result.open("rb") as f:
            status,entry,units=original.free_response(f)
            assert not f.read(1)
        parts=[words[x] for x in units]
        generated=(sep if prompt and units else b"")+sep.join(parts)
        answer=dict(prompt=prompt,arm=arm,generated=generated.decode(),status=status,
                    emitted_units=len(units),cycle_entry=entry if status=="cycle" else None)
        if explain:
            decisions=[]
            for d in DECISION.iter_unpack(Path(str(result)+".trace").read_bytes()):
                step=dict(local=show(d[LOCAL_CHOICE]),chosen=show(d[CHOICE]))
                if d[CONTACT]:
                    step["held"]=dict(observed=show(d[SOURCE]),distance=d[AGE],proposal=show(d[GAP]))
                if d[PATH]:
                    step["matching"]=dict(length=d[LENGTH],proposal=show(d[SUGGESTED]),
                                          origin="observed" if d[EXTERNAL] else "projected")
                decisions.append(step)
            answer["decisions"]=decisions
        return answer


if __name__=="__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled")
    parser=ArgumentParser()
    parser.add_argument("experiment",type=Path)
    parser.add_argument("--arm",choices=ARMS,default="full")
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--explain",action="store_true")
    opts=parser.parse_args()
    print(json.dumps(generate(opts.experiment,opts.arm,opts.prompt,opts.explain),indent=2,ensure_ascii=False))
