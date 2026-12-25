"""Instrumented, fixed switching circuit on actual native scores.

For each question, take the better of two MaxSim scores. Also run an arm
with the supplied constraint that the two questions need distinct records.
No comparator receives the task, record identity, user words, or labels.
The paired arm is a diagnostic and consumes two questions, not a chat policy.
"""
from collections import defaultdict,Counter
from itertools import combinations
from math import floor
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import HERE, SRC, read, sha, save, get, design
sys.path.insert(0,str(SRC/'generation'))
from pulse import Circuit,bits

def signals():
    p=HERE/'alignment'
    assert sha(p/'records.json')=='2bdb5282af802aa3c873b16f264820c6144d7cdec0732b048d62b602798f577a'
    assert all(sha(p/k)==h for k,h in get(p/'records.json').items())
    assert sha(SRC/'generation/pulse.py')==get(p/'freeze.json')['inputs']['pulse.py']
    tags=get(p/'tags.json')['observations']
    inputs=[tuple(s.split('\t')) for s in (p/'pairs.tsv').read_text().splitlines()]
    observed={}
    for (q,d),z in zip(inputs,(p/'stdout').read_text().splitlines(),strict=True):
        line=z.split()
        native,window,start,count,status=map(int,line[:5])
        row=list(map(float.fromhex,line[5:]))
        t,c,n,ids=tags[q]
        pieces=[bytes.fromhex(x.split(':')[1]).decode() for x in ids]
        assert (t,c,n)==(start,count,start+count+1)
        assert pieces[1]=='[Q] ' and ''.join(pieces[2:])==q and pieces[-1]=='?'
        assert start==4 and status==0 and len(row)==32
        # All sums checked positive here. Same round-to-nearest as the native path.
        def score(rows):
            assert sum(rows)>0
            return floor(sum(rows)*1e6+0.5)
        assert score(row)==native and score(row[start:start+count])==window
        observed[q,d]=dict(native=native,window=window,question=score(row[2:n-1]),
                           unpadded=score(row[:n]),pad=score(row[n:]))
    assert len(observed)==412
    found=set()
    for parent in (HERE/'run/native', HERE/'contrast'):
        for path in parent.glob('query-*.out'):
            q=path.with_suffix('').read_text()
            for s in path.read_text().splitlines():
                _,v,k=map(int,s.split('|'))
                d=(parent/f'ingest-{k}').read_text()
                if (q,d) in observed:
                    assert observed[q,d]['native']==v
                    found.add((q,d))
    assert found==observed.keys()
    return observed

def router():
    # All terms are nonnegative and below 2^26. One more bit for the sum.
    c=Circuit(108)
    a,b,d,e=(tuple(c.pins[i:i+27])for i in range(0,108,27))
    first=c.greater(b,a)
    second=c.greater(e,d)
    crossed=c.greater(c.add(b,d),c.add(a,e))
    c.outputs=(first,second,crossed,c.NOT(crossed))
    return c

def check(observed):
    p=HERE/'branch'
    lock=get(p/'grades.lock')
    assert sha(p/'grades.lock')=='91540c007fabd139b327ff062a11d8a64f70c8883d79ac496b2f19ed4d410db9'
    assert all(sha((HERE if name.endswith('.py') else p)/name)==v for name,v in lock.items())
    rows,singles,sheet,marked=read()
    review=get(p/'grades.json')
    assert sheet.keys()==review.keys() and all(dict(review[k],mark=None)==v for k,v in sheet.items())
    labels={k:(label or review[key]['mark']) for k,(label,key) in marked.items()}
    cells=defaultdict(list)
    records={x['i']:x for x in rows}
    for i,x in records.items():
        cells[tuple(x['docs'])].append(i)
        labels[i,None]=x['grade']
    assert len(cells)==192 and all(len(a)==4 for a in cells.values())
    c=router()
    literal=set()
    calls=0
    def decide(z):
        nonlocal calls
        assert all(0<=v<2**26 for v in z)
        vals=sum((bits(v,27)for v in z),())
        a,b,d,e=z
        x,y,u,v=c.run(vals)
        # The native MaxSim route is checked in the tick simulation on every
        # distinct set of four scores. All masks also get an arithmetic check.
        if z not in literal and arm=='native':
            assert c.literal(vals)==(x,y,u,v)
            literal.add(z)
        calls+=1
        assert (x,y,u,v)==(b>a,e>d,b-a>e-d,b-a<=e-d)
        return (x,y),(u,v)
    entries=[]
    ties=Counter()
    for docs,indices in cells.items():
        for i,j in combinations(indices,2):
            rec=[records[i],records[j]]
            decisions={'both':(None,None)}
            for arm in ('native','window','question','unpadded','pad'):
                z=tuple(observed[x['question'],d][arm] for x in rec for d in docs)
                picks,pair=decide(z)
                decisions[arm]=picks
                if arm=='native':
                    decisions['exclusive']=pair
                ties[arm]+=int(z[0]==z[1])+int(z[2]==z[3])
                ties['allocation_'+arm]+=z[0]+z[3]==z[1]+z[2]
            entries.append((i,j,decisions))
    assert len(entries)==1152
    # No of-type group labels enter the decision.
    groups=defaultdict(lambda:defaultdict(Counter))
    singles_count=defaultdict(lambda:defaultdict(Counter))
    for i,j,answers in entries:
        a,b=(records[k]['task'].split('_') for k in (i,j))
        kind='same_request' if a[0]==b[0] else 'same_bus' if a[1]==b[1] else 'different_bus'
        good=lambda k,pos: labels[k,pos]=='S'
        def evidence(k,pos):
            x=records[k]
            return pos is not None and (x['task'].startswith('time_')==x['docs'][pos].startswith('On '))
        for name,(x,y) in answers.items():
            g=groups[kind][name]
            ok=good(i,x) and good(j,y)
            ok_base=good(i,None) and good(j,None)
            ok_rank=good(i,answers['native'][0]) and good(j,answers['native'][1])
            g.update(pairs=1,both_sources_correct=int(evidence(i,x) and evidence(j,y)),both_replies_correct=int(ok),
                     gains_vs_full=int(ok and not ok_base),losses_vs_full=int(ok_base and not ok),
                     gains_vs_native=int(ok and not ok_rank),losses_vs_native=int(ok_rank and not ok))
            if kind=='same_bus':
                for k,pos in ((i,x),(j,y)):
                    row=records[k]
                    s=singles_count[row['task'].split('_')[0]][name]
                    s.update(total=1,correct=int(good(k,pos)),evidence=int(evidence(k,pos)),
                             gains=int(good(k,pos) and not good(k,None)),losses=int(good(k,None) and not good(k,pos)))
    note=dict(grades=sha(p/'grades.lock'),trace=sha(HERE/'alignment/records.json'),layout=c.size(),
              code=sha(__file__),calls=calls,physical_replays=len(literal),ties=ties,paired=groups,individual=singles_count)
    save(p/'decisions.json',entries)
    save(p/'scores.json',dict(note,decisions=sha(p/'decisions.json')))
    print(c.size(),'calls',calls,'all distinct native quadruples verified in literal simulation',len(literal))
    for group,values in groups.items():
        print(group,'pairs, both sources, both replies, gains/losses v full, gains/losses v independent')
        for k,v in values.items():
            print(k,*v.values())
    for group,values in singles_count.items():
        print(group,'total, correct, evidence, gains/losses')
        for k,v in values.items():
            print(k,*v.values())
    print('Branch results',sha(p/'scores.json'))

if __name__=='__main__':
    assert __debug__
    check(signals())
