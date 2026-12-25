"""What information did the new two-way selector actually require?

Development analysis on sealed historical traces. The first selector
latched on agreement before there was a dispute. Compare waiting for
the first proposed change and then checking only the *current* position
hit. The address reader's private pool still updates on every token.
Also try checking only for ambiguity after the last emitted ID, without
requiring the learned address to be present in that pool for a veto.
The address proposal itself stays intact in every comparison.

Count which prefixes require the second forecast under the original
early selector. If the main greedy ID is not exclusive to the winning
source, no focused ID can change the choice. If the address has already
won, the focused ID is also irrelevant. Count requested forecasts, and
separately the number of steps including feeding prefixes from scratch
through the last such request. Neither is a device latency.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare_panels import HERE,load,get,save,sha,readlines,questions
from together import Circuit,bits

def gate():
    # One decision at first proposed edit. Sources remain separate and
    # their state is identical through the entire prefix of this choice.
    c=Circuit(4)
    edit_a,edit_b,veto,eligible=c.pins
    c.outputs=(c.AND(c.AND(edit_b,c.NOT(edit_a)),c.NOT(veto)),
               c.AND(eligible,c.NOT(veto)))
    for k in range(16):
        w=bits(k,4)
        a,b,v,e=w
        assert c.literal(w)==c.run(w)==(int(b and not a and not v),int(e and not v))
    return c

def measure():
    d=HERE/'merge-01'
    m=get(d/'results.json')
    assert m['capture']==sha(d/'sealed.json')
    assert all(sha(d/k)==s for k,s in get(d/'sealed.json')['files'].items())
    assert all(sha(k)==s for k,s in get(d/'freeze.json')['code'].items())
    for p in [HERE/'follow',HERE/'together']:
        assert all(sha(p/k)==s for k,s in get(p/'sealed.json')['files'].items())
    event={(k,i):ids for k,i,arm,_,ids in readlines(d/'traces') if arm=='event'}
    A={(k,i):trace for k,i,arm,trace in readlines(HERE/'follow/answers.jsonl') if arm=='follow'}
    B={(k,i):(pick,trace)for k,i,arm,pick,trace in readlines(HERE/'together/responses.jsonl')if arm=='together'}
    inp=get(HERE/'together/inputs.json')
    circuit=gate()
    tally=defaultdict(Counter)
    chosen={}
    for k,i,p,views,docs,scores in inp:
        key=k,i
        left=A[key]
        best,right=B[key]
        assert best==scores.index(max(scores))
        pool=docs[best]
        exclusive=set(pool)-set(docs[1-best])
        assert 7 not in exclusive
        # All polls before the first change use identical emitted prefixes.
        modes=('early','current','predecessor','distinct_next','edit')
        decisions={}
        history=False
        prefix=[]
        reads=[]
        for j,(a,b)in enumerate(zip(left,right)):
            g,y,h=a[:3]
            z,f,_,_,u=b
            assert g==z and u==(f if g in exclusive and f in exclusive else g)
            history=history or bool(h)
            after=[t for x,t in zip(pool,pool[1:]) if prefix and x==prefix[-1]]
            votes=(history,h,len(after)>1 and g in after,len(set(after))>1 and g in after,False)
            for name,v in zip(modes,votes,strict=True):
                use,need=circuit.run(tuple(map(int,(g!=y,g!=u,v,g in exclusive))))
                if name=='early' and need:reads.append(j)
                if g!=u or g!=y:
                    decisions[name]=bool(use)
            if decisions:break
            prefix.append(g)
        if not decisions:
            assert len(prefix)==len(left)==len(right) and prefix[-1]==7
            decisions={w:False for w in modes}
        if decisions['early']:
            assert not history and reads[-1]==j
            reads.extend(r for r in range(j+1,len(right)) if right[r][0] in exclusive)
        chosen[key]=(decisions,reads,len(views[best]))
    assert len(chosen)==len(inp)==len(event)==1868
    a,_=load(HERE/'follow')
    b,_=load(HERE/'together')
    breakdown=defaultdict(Counter)
    for key,x in questions():
        prop=a[key]['follow']
        both=b[key]['together']
        base=a[key]['full']
        choose,reads,pre=chosen[key]
        actual=both if choose['early'] else prop
        assert actual['ids']==event[key] and actual['ids'][-1]==7
        for band in ['all','destination'if key[0]=='relations' and x['task'].startswith('route_') else 'time']:
            cost=breakdown[band]
            cost['questions']+=1
            cost['gen_steps_including_end']+=len(event[key])
            cost['second_requests']+=len(reads)
            cost['focused_prefills']+=bool(reads)
            cost['prefill_ids_if_always']+=pre
            cost['prefill_ids_on_demand']+=pre*bool(reads)
            cost['second_steps_with_prefix']+=reads[-1]+1 if reads else 0
        for mode,r in choose.items():
            selected=both if r else prop
            ok=selected['grade']=='S'
            t=tally[mode]
            t['questions']+=1
            t['correct']+=ok
            t['gain_vs_full']+=ok and base['grade']!='S'
            t['loss_vs_full']+=not ok and base['grade']=='S'
            t['changed_from_early']+=actual['ids']!=selected['ids']
            t['gain_vs_early']+=ok and actual['grade']!='S'
            t['loss_vs_early']+=not ok and actual['grade']=='S'
    for s in ('early','edit'):
        v=m['summary']['all']['event'if s=='early'else s]
        for name in ('correct','gain_vs_full','loss_vs_full'):assert tally[s][name]==v[name]
    print('Outcome by veto',dict(tally))
    print('Focused forecast requests',dict(breakdown))
    save(d/'disagreement.json',dict(code=sha(__file__),parent=sha(d/'results.json'),layout=circuit.size(),
                                    modes=tally,queries=breakdown))

if __name__=='__main__':
    assert __debug__
    measure()
