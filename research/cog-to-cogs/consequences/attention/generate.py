"""Read the learned attention checkpoint and optionally print each proposal."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
from measure import (ARMS, DEC, LOCAL, MATCH, AFTER, GAP, SOURCE, AGE, BINDING,
                     CHOICE, POSITION, LENGTH, DEPTH, infer, original, verify)
from stream import load, write


def generate(base,root,arm,prompt,explain):
    run=root/"run"
    verify(base,run)
    words=[None]+[w.encode() for w in load(base/"tape/vocab.json")[1:]]
    sep=bytes.fromhex(load(base/"tape/prepared.json")["separator"])
    vocab={w:i for i,w in enumerate(words)}
    def show(x):
        return words[x].decode() if x>0 else None if x<0 else "<END>"
    with TemporaryDirectory(dir=root) as folder:
        src,out=Path(folder)/"prompt",Path(folder)/"answer"
        with src.open("xb") as f:
            write(f,(*original.ids(prompt.encode(),vocab,sep),0))
        infer(base,run,"free",src,out,arm)
        with out.open("rb") as f:
            status,entry,emitted=original.free_response(f)
            assert not f.read(1)
        text=(sep if prompt and emitted else b"")+sep.join(words[x] for x in emitted)
        response=dict(prompt=prompt,arm=arm,generated=text.decode(),emitted_units=len(emitted),
                      status=status,cycle_entry=entry if status=="cycle" else None)
        if explain:
            steps=[]
            for d in DEC.iter_unpack(Path(str(out)+".trace").read_bytes()):
                item=dict(local=show(d[LOCAL]),after_matching=show(d[MATCH]),depth=d[DEPTH],
                          after_gap=show(d[AFTER]),chosen=show(d[CHOICE]))
                if d[AGE]:
                    item["gap"]=dict(source=show(d[SOURCE]),distance=d[AGE],proposal=show(d[GAP]))
                if d[LENGTH]:
                    item["binding"]=dict(position=d[POSITION]-1,length=d[LENGTH],proposal=show(d[BINDING]))
                steps.append(item)
            response["decisions"]=steps
        return response


if __name__=="__main__":
    if not __debug__:
        sys.exit("Enable assertions")
    parser=ArgumentParser()
    parser.add_argument("consequences",type=Path)
    parser.add_argument("attention",type=Path)
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--arm",choices=ARMS,default="learned")
    parser.add_argument("--explain",action="store_true")
    args=parser.parse_args()
    print(json.dumps(generate(args.consequences,args.attention,args.arm,args.prompt,args.explain),
                     indent=2,ensure_ascii=False))
