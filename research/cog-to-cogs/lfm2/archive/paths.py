"""Exact finite differences of the measured two-token margin.

Hold prefix and last input fixed. Treat the 16 interventions as a Boolean
table with four coordinates. Score = other minute minus printed minute.
Each term is the mean change when that part is switched from the confirmed
state to the reversed state over the 24 possible orders. This is a
descriptive allocation of interactions, not a prescribed path or timing.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carry as c

def detail():
    p=c.HERE/'carry-01'
    assert all(c.sha(p/k)==v for k,v in c.get(p/'sealed.json').items())
    receipt=c.get(p/'results.json')
    assert receipt['capture']==c.sha(p/'sealed.json')
    assert receipt['code']==c.sha(c.HERE/'carry.py')
    raw=iter(c.lines(p/'carry.jsonl'))
    refs=c.get(c.HERE/'margin-01/results.json')['records']
    counts=Counter()
    names={1:'prompt',2:'generated_key',4:'generated_value',8:'convolution'}
    stats=defaultdict(Counter)
    totals=Counter()
    n=0
    for rec,((j,i),s,_) in zip(refs,c.material(),strict=True):
        assert rec['j']==j
        # Positive = preference for the assignment after the reversal.
        sign=-1 if rec['printed']==s[2] else 1
        next(raw)
        next(raw)
        values={}
        for f in (0,1):
            for mask in range(16):
                side,m,*v,a,b=next(raw)
                assert (side,m)==(f,mask)
                state=mask^(f*15)
                assert values.setdefault(state,v)==v
                if f==1:counts['reciprocal_matches']+=1
        margin={k:sign*(Fraction(float.fromhex(x))-Fraction(float.fromhex(y))) for k,(_,x,y,_)in values.items()}
        assert margin[0]==-rec['scores']['correct'][1] and margin[15]==-rec['scores']['reversed'][1]
        changes=Counter()
        for order in permutations(names):
            prev=0
            for k in order:
                changes[k]+=margin[prev|k]-margin[prev]
                prev|=k
        assert sum(changes.values())==24*(margin[15]-margin[0])
        n+=1
        counts['nonadditive']+=sum((margin[k]-margin[0])for k in names)!=margin[15]-margin[0]
        counts['shift_correctly']+=margin[15]>margin[0]
        counts['winner_change']+=values[0][0]!=values[15][0]
        totals['all']+=margin[15]-margin[0]
        for k,name in names.items():
            effect=changes[k]/24
            d=[margin[s|k]-margin[s] for s in range(16) if not s&k]
            r=stats[name]
            r['all_moves_toward_reversal']+=min(d)>0
            r['all_moves_away']+=max(d)<0
            r['sign_depends_on_other_parts']+=min(d)<0<max(d)
            r['mean_effect_positive']+=effect>0
            r['mean_effect_negative']+=effect<0
            totals[name]+=effect
    assert next(raw,None)is None and n==50
    assert sum(totals[k]for k in names.values())==totals['all']
    means={k:float(v/n)for k,v in totals.items()}
    print(counts,dict(stats),means)
    c.save(p/'paths.json',dict(scores=c.sha(p/'results.json'),code=c.sha(__file__),counts=counts,
           effects=stats,n=n,mean_margin_change=means,exact_total={k:str(v)for k,v in totals.items()}))

if __name__=='__main__':
    assert __debug__
    detail()
