"""Where does the answer-start ranking get its distinction?

Recompute with integer weights independently of both bit-stream executables.
Compare loss of a distinction in all-line competition with the same comparison
restricted by the auditor to only the two printed positions. The latter is an
explanation; those two locations are never supplied to the learner.
"""
import re
import sys
import json
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import why as w

def study():
    root=w.HERE/'opening'
    assert w.sha(w.HERE/'why.py')==w.get(root/'votes.json')['code']
    v,weights=w.checkpoint(w.B/'direct-02/train/full.model')
    xs=w.get(w.HERE/'run/cases.json')
    qd=[(q,d) for q,d in xs if len(d)==2]
    qd.extend((x['question'],x['docs']) for x in map(json.loads,(w.SRC/'relations/turns.jsonl').read_bytes().splitlines())
              if x['kind']=='ordinary' and x['task'].startswith('time_'))
    order=Counter()
    ties=0
    runners=Counter()
    left=Counter()
    margins=[]
    counts=defaultdict(Counter)
    interventions={'second':(22,23,24,25,34),'distance':(9,10,11,19,20,27),'left':(9,)}
    for q,docs in qd:
        mem=w.A.Evidence('\n'.join(docs))
        keys=w.A.build.tokens(q)
        votes={(a,k):w.profile(mem,keys,line,k,v,weights)for a,line in enumerate(mem.lines)for k in range(len(line))}
        totals={k:sum(values.values())for k,values in votes.items()}
        x,y=sorted(totals,key=totals.get,reverse=True)[:2]
        margins.append(totals[x]-totals[y])
        ties+=totals[x]==totals[y]
        t=next(i for i,d in enumerate(docs)if d.startswith("On "))
        places=[(t,len(w.A.build.tokens(docs[t][:m.start(2)])),m[1])for m in
            re.finditer(r'\b([A-Z]) (?:leaves )?at (\d\d:\d\d)',docs[t])]
        assert len(places)==2
        bus=q.split('bus ')[1][0]
        assert [p[2]for p in places if p[:2]==x]==[bus]
        assert set([x,y])=={p[:2]for p in places}
        line=mem.lines[x[0]]
        last=max(k for k in range(x[1])if line[k]in keys)
        assert line[last]==bus.lower()
        left[str(x[1]-last)]+=1
        order[str(x[1])]+=1
        runners[str(y[1])]+=1
        for name,fields in interventions.items():
            subset={k:sum(a[f] for f in fields) for k,a in votes.items()}
            remainder={k:totals[k]-subset[k] for k in votes}
            for f,data in [('alone',subset),('others',remainder)]:
                g=counts[name+'/'+f]
                g['correct_start']+=max(data,key=data.get)==x
                g['correct_sentence']+=max(data,key=data.get)[0]==t
                g['better_among_two']+=data[x]>data[y]
                g['tied_among_two']+=data[x]==data[y]
                g['worse_among_two']+=data[x]<data[y]
    return dict(code=w.sha(__file__),votes=w.sha(root/'votes.json'),n=len(qd),ties=ties,
                smallest=min(margins),largest=max(margins),winners=order,runners=runners,previous=left,counts=counts)

if __name__=='__main__':
    assert __debug__
    result=study()
    print(result)
    w.save(w.HERE/'opening/which.json',result)
