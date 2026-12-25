"""Post-run timing experiment on two fixed token policies. Development.

RAW. The source-position read helped time questions. Comparing full-context
and focused forecasts helped destinations. Can the moment of a match choose
between them using no task identifier?

NODES. Two latches in a switching circuit, initially blank. Before either
one fires, both proposals use the complete emitted prefix and the same main
forecast. Commit to the position read on its first hit, including agreement.
Commit to the two-forecast read on its first proposed change. Position wins
a simultaneous event. Carry the chosen path through EOG. No hindsight
selection, retokenization or prefix splicing. No other policy is queried
after the switch, and until it fires both token streams are identical.

REFLECT. Compare (a) deciding at the start from just source agreement;
(b) waiting for an actual edit from either side, with the position taking
priority on ties, and (c) swapping that priority. Require every tap to
pass literal simulation for all combinations of the small latch inputs.

SYNTHESIZE. Seal token choices before reading the original grades. Score
all 1,868 historical cases, including losses and same-bus time/destination
pairs. These figures reuse the two captures and cost two forecasts before
the decision. They do not measure run time or imply new held-out evidence.
"""
from pathlib import Path
from collections import Counter
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from together import HERE,Circuit,bits,get,save,sha
from check import readlines

def selector():
    c=Circuit(8)
    won_left,won_right,hit,edit,other,wait,reverse,initial=c.pins
    # inputs 0/1 are the persistent latches; 'initial' is the optional
    # immediate bypass to the second path when the address was disabled.
    def union(a,b):return c.XOR(c.XOR(a,b),c.AND(a,b))
    left=c.choose(wait,edit,hit)
    right=union(initial,other)
    ready=c.NOT(union(won_left,won_right))
    pick=c.AND(left,c.NOT(c.AND(right,reverse)))
    a=union(won_left,c.AND(ready,pick))
    b=union(won_right,c.AND(ready,c.AND(right,c.NOT(pick))))
    c.outputs=(a,b)
    return c

def run(out):
    left,right=HERE/'follow',HERE/'together'
    for d in [left,right]:assert all(sha(d/name)==h for name,h in get(d/'sealed.json')['files'].items())
    c=selector()
    for x in range(256):
        pins=bits(x,8)
        a,b,hit,edit,other,wait,reverse,initial=pins
        ref=(a,b)
        if not (a or b):
            l=edit if wait else hit
            r=initial or other
            ref=(int(l and not(r and reverse)),int(r and (reverse or not l)))
        assert c.run(pins)==c.literal(pins)==ref
    out.mkdir()
    inputs={str(d):sha(d) for d in [Path(__file__),HERE/'merge_grades.py',left/'sealed.json',right/'sealed.json',
             HERE/'follow.py',HERE/'together.py']}
    save(out/'freeze.json',dict(code=inputs,layout=c.size(),latch_truth_table=256))
    A={(k,i):trace for k,i,arm,trace in readlines(left/'answers.jsonl') if arm=='follow'}
    B={(k,i):trace for k,i,arm,j,trace in readlines(right/'responses.jsonl') if arm=='together'}
    p=get(left/'inputs.json')
    assert A.keys()==B.keys()=={(k,i)for k,i,*_ in p} and len(A)==len(p)==1868
    decisions=Counter()
    with (out/'traces').open('x')as f:
        for (k,i,prompt,doc,loc,enable),(z,h,q,*_)in zip(p,get(right/'inputs.json'),strict=True):
            assert (k,i,prompt)==(z,h,q)
            a,b=A[k,i],B[k,i]
            for arm in ('event','source','edit','reverse'):
                first=0
                second=0
                path=[]
                latch=None
                while True:
                    j=len(path)
                    hit=edit=change=0
                    if not first and not second:
                        assert a[j][0]==b[j][0]
                        hit=a[j][2]
                        edit=int(a[j][0]!=a[j][1])
                        change=int(b[j][0]!=b[j][-1])
                        assert not edit or hit
                        if arm=='source':
                            hit=enable
                            change=0
                    pins=(first,second,hit,edit,change,int(arm in ('edit','reverse')),
                          int(arm=='reverse'),int(arm=='source' and not enable))
                    first,second=c.run(pins)
                    assert first+second<=1
                    if latch is None and first+second:
                        latch=[j,first,hit,edit,change]
                    if second:y=b[j][-1]
                    elif first:y=a[j][1]
                    else:
                        assert a[j][1]==b[j][-1]==a[j][0]
                        y=a[j][0]
                    path.append(y)
                    if y==7:break
                assert path==([z[-1]for z in b]if second else [z[1]for z in a])
                print(json.dumps([k,i,arm,latch,path],separators=(',',':')),file=f)
                decisions[arm]+=len(path)
    assert all(sha(f)==h for f,h in inputs.items())
    save(out/'sealed.json',dict(files={f.name:sha(f)for f in out.iterdir()},decisions=decisions))
    print('Sealed',sha(out/'sealed.json'),decisions)

if __name__=='__main__':
    assert __debug__
    run(HERE/'merge-01')
