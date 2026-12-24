"""Replay binding decisions and check that every other credit is preserved."""
from collections import Counter
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from consolidate import ATTENTION, HERE, verify
from replay_choices import ARMS, EVENT, NONE, Reader, Replay, block, decode
from stream import digest, load, save


def credits(folder):
    with (folder/"credit.bin").open("rb") as f:
        result={(a,b):[x,y] for a,b,x,y in struct.iter_unpack("<4I",block(f,4))}
        assert not f.read(1)
        return result


def replay(base,first,root,reader):
    run=root/"run"
    tape=memoryview((base/"tape/train.bin").read_bytes()).cast("I")
    earlier=EVENT.iter_unpack((first/"run/choices.bin").read_bytes())
    selections=memoryview((run/"selected.bin").read_bytes()).cast("I")
    history=[0]
    stats=Counter()
    for t,(y,d,selected) in enumerate(zip(tape,earlier,selections,strict=True),1):
        stats["events"]+=1
        a,b=d[3:5]
        answer=a
        if b!=NONE and b!=a:
            stats["offered"]+=1
            probe=reader.m.obs.links[history[-1]]
            if not reader.visits[probe]:
                stats["missing_probe"]+=1
            else:
                result=reader.predict(history,history,a,(NONE,NONE,0),4)
                assert result[4]==b and result[8:10]==d[8:10]
                answer=result[5]
                if (probe<<32)|b not in reader.counts:
                    stats["new_transition"]+=1
                    stats["new_accepted"]+=answer==b
                for broad,fine,left,right in reader.pending:
                    if broad&7!=4:
                        continue
                    assert (left,right)==(a,b)
                    stats["trials"]+=1
                    if y in (a,b):
                        stats["decisive"]+=1
                        for k in (0,fine):
                            reader.credit[broad,k][int(y==b)]+=1
        assert answer==selected,t
        stats["gains"]+=answer==y and a!=y
        stats["losses"]+=answer!=y and a==y
        if y:
            history.append(y)
        else:
            reader.pending=[]
            for j,target in enumerate(history[1:]+[0],1):
                reader.observe(history[:j],target,t-len(history)+j)
            history=[0]
    stats["binding_addresses"]=len(reader.credit)
    for key,counts in credits(first/"run").items():
        if key[0]&7!=4:
            reader.credit[key]=counts
    assert reader.credit==credits(run)
    stats["written"]=len(reader.credit)
    del reader.first
    return stats


def audit(base,first,root,out):
    trained=verify(base,first,root/"run")
    reader=Replay(Reader(base))
    training=replay(base,first,root,reader)
    assert all(trained["training"][k]==v for k,v in training.items())
    print("Rebuilt",training,flush=True)
    folder=root/"eval"
    result=load(folder/"validation.json")
    assert result["inputs"]["reader"]==digest(HERE/"compare.py")
    assert result["inputs"]["sealed"]==digest(root/"run/sealed.json")
    for n,h in result["recordings"].items():
        assert digest(folder/n)==h
    checks,examples={},{}
    for name in ARMS:
        c=checks[name]=decode(reader,base,folder,name,examples)
        scores=result["forced"]["scores"][name]
        assert c["text"]==scores["text"]["total"] and c["correct"]==scores["text"]["correct"]
        assert c["responses"]==result["prompts"] and c["emitted"]==result["free"][name]["counts"]["emitted"]
        print(name,c,flush=True)
    save(out,dict(training=training,decisions=checks,examples=examples,reader=digest(Path(__file__)),
                  common=digest(ATTENTION/"replay_choices.py"),validation=digest(folder/"validation.json")))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=5:
        sys.exit("python -IB audit.py CONSEQUENCES ATTENTION CONSOLIDATION NEW_RECEIPT")
    audit(*map(Path,sys.argv[1:]))
