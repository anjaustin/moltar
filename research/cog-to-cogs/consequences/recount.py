"""Verify training from the other direction: propagate every first cue forward."""
from array import array
from collections import defaultdict
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from build import verify
from stream import digest, save
from replay import NONE, block, rules


class Outcome:
    __slots__ = "y","first","witness","end","wins","losses","state","count"

    def __init__(self,y,t,end):
        self.y,self.first,self.end = y,t,end
        self.witness=self.wins=self.losses=self.state=self.count=0


def recount(base, out):
    run=base/"run"
    seal=verify(base/"tape",run)
    with (run/"states.bin").open("rb") as f:
        for stride in (3,4,2):
            block(f,stride)
        contacts=block(f,10)
    remaining={(s,x):tuple(values) for s,x,*values in struct.iter_unpack("<10I",contacts)}
    assert len(remaining)*10==len(contacts)
    read,move=rules(True)
    tape=array("I",[0])
    tape.frombytes((base/"tape/train.bin").read_bytes())
    reference=memoryview((run/"local/commitments.bin").read_bytes()).cast("I")[4::6]
    earlier=defaultdict(list)
    row={}
    for t,s in enumerate(tape[1:],1):
        if s:
            row.setdefault(s,t)
        else:
            for x,j in row.items():
                if j+3<=t:
                    earlier[x].append((j,t))
            row.clear()
    assert not row
    known,ready,votes,errors,place=(array("I",[0])*len(tape) for _ in range(5))
    winner,cue=(array("I",[NONE])*len(tape) for _ in range(2))
    messages=distinct=contests=challenges=zero=learned=0
    by_wins=defaultdict(int)
    for s,spans in earlier.items():
        leaders={}
        alternatives={}
        hits=defaultdict(int)
        visits=defaultdict(int)
        for j,end in spans:
            for t in range(j+3,end+1):
                x=tape[t-1]
                local=reference[t-1]
                messages+=1
                old=leaders.get(x)
                if old:
                    known[t]+=1
                    if (old.witness and old.wins>old.losses and old.count>hits[x]
                            and not read[old.state]):
                        ready[t]+=1
                        if (old.wins,-old.losses,-j)>(votes[t],-errors[t],-place[t]):
                            votes[t],errors[t],place[t]=old.wins,old.losses,j
                            winner[t],cue[t]=old.y,s
                y=tape[t]
                if old and old.y!=local and local!=NONE:
                    contests+=1
                    if y in (local,old.y):
                        challenges+=1
                        old.wins+=y==old.y
                        old.losses+=y==local
                        old.state=move[old.state,int(y==local)]
                    else:
                        zero+=1
                hits[x]+=local==y
                visits[x]+=1
                key=x,y
                response=alternatives.get(key)
                if response is None:
                    response=alternatives[key]=Outcome(y,t,end)
                if response.end!=end and not response.witness:
                    response.witness=t
                response.count+=1
                if not old or (response.count,-response.first)>(old.count,-old.first):
                    leaders[x]=response
        distinct+=len(alternatives)
        for x,o in leaders.items():
            if o.witness and o.wins>o.losses and o.count>hits[x] and not read[o.state]:
                actual=(o.y,o.wins,o.losses,o.state,o.first,o.witness,visits[x],o.count)
                assert remaining.pop((s,x))==actual
                learned+=1
                by_wins[o.wins]+=1
    assert not remaining
    reported=bytearray(len(tape))
    activations=gains=losses=0
    raw=(run/"reports.bin").read_bytes()
    for t,n,r,w,c in struct.iter_unpack("<5I",raw):
        assert not reported[t] and tape[t-1]
        reported[t]=1
        assert (n,r,w,c)==(known[t],ready[t],winner[t],cue[t])
        if r:
            activations+=1
            gains+=tape[t]==w and reference[t-1]!=w
            losses+=tape[t]!=w and reference[t-1]==tape[t]
    assert sum(reported)==seal["tape"]["units"]
    checks=dict(reports=messages,distinct_responses=distinct,prior_comparisons=sum(known),
                retained=learned,prequential_activations=activations,prequential_gains=gains,
                prequential_losses=losses)
    assert all(seal["learning"][k]==v for k,v in checks.items())
    for k,v in dict(different=contests,both_wrong=zero,challenges=challenges).items():
        assert seal["learning"]["feedback"][k]==v
    receipt=dict(checks=checks,contests=contests,joint_misses=zero,challenges=challenges,
                 with_one_win=by_wins[1],decisions=sum(reported),reader=digest(Path(__file__)),
                 checkpoint=digest(run/"sealed.json"))
    save(out,receipt)
    print(receipt)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3:
        sys.exit("python -IB recount.py EXPERIMENT NEW_RECEIPT")
    recount(*map(Path,sys.argv[1:]))
