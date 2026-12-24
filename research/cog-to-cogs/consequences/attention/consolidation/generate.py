"""Use the verified delayed-write preferences with the original attention reader."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
from consolidate import verify
from measure import ARMS, infer, original
from stream import load, write


def generate(base,first,root,arm,prompt):
    verify(base,first,root/"run")
    sep=bytes.fromhex(load(base/"tape/prepared.json")["separator"])
    words=[None]+[s.encode() for s in load(base/"tape/vocab.json")[1:]]
    vocab={w:i for i,w in enumerate(words)}
    with TemporaryDirectory(dir=root) as folder:
        src,out=Path(folder)/"prompt",Path(folder)/"answer"
        with src.open("xb") as f:
            write(f,(*original.ids(prompt.encode(),vocab,sep),0))
        infer(base,root/"run","free",src,out,arm)
        with out.open("rb") as f:
            status,entry,units=original.free_response(f)
            assert not f.read(1)
        text=(sep if prompt and units else b"")+sep.join(words[x] for x in units)
    return dict(arm=arm,prompt=prompt,generated=text.decode(),status=status,
                emitted_units=len(units),cycle_entry=entry if status=="cycle" else None)


if __name__=="__main__":
    if not __debug__:
        sys.exit("Enable assertions")
    parser=ArgumentParser()
    for name in ("consequences","attention","consolidation"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--arm",choices=ARMS,default="learned")
    args=parser.parse_args()
    print(json.dumps(generate(args.consequences,args.attention,args.consolidation,args.arm,args.prompt),
                     ensure_ascii=False,indent=2))
