"""Weighting controls on the 50 qualification prefixes. Post-run analysis.

Give each triple a single observation (its confirmed prefix). Separately
restrict to the cases where all three free runs emit the exact same prefix,
to test whether the direction is visible without ever forcing a token.
Rebuild the interaction calculation from the subset weights for 0..3
earlier components. Do not count changes of margin as correct replies.
"""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
from math import comb
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carry as c

def run():
    p=c.HERE/'carry-01'
    assert all(c.sha(p/k)==v for k,v in c.get(p/'sealed.json').items())
    assert c.get(p/'results.json')['capture']==c.sha(p/'sealed.json')
    prev=c.get(p/'paths.json')
    assert prev['scores']==c.sha(p/'results.json')
    raw=iter(c.lines(p/'carry.jsonl'))
    ref=c.get(c.HERE/'margin-01/results.json')['records']
    preferred={j:(z['correct']['ids'][:z['correct']['cut']],len(prefixes)) for j,key,z,prefixes in c.cells()}
    panels=defaultdict(Counter)
    names=['prompt','generated_key','generated_value','convolution']
    sums=Counter()
    for r,((j,i),items,_)in zip(ref,c.material(),strict=True):
        group,n=preferred[j]
        table=[next(raw) for _ in range(34)]
        sign=-1 if r['printed']==items[2]else 1
        v={index:sign*(Fraction(float.fromhex(x))-Fraction(float.fromhex(y)))for _,index,_,x,y,*_ in table[2:18]}
        assert v[0]==-r['scores']['correct'][1] and v[15]==-r['scores']['reversed'][1]
        effects={}
        for i,name in enumerate(names):
            bit=1<<i
            effects[name]=sum((v[k|bit]-v[k])/(4*comb(3,k.bit_count()))for k in v if not k&bit)
            sums[name]+=effects[name]
        assert sum(effects.values())==v[15]-v[0]
        for panel in ['all']+(['confirmed']if r['prefix']==group else [])+(['same']if n==1 else []):
            z=panels[panel]
            z['n']+=1
            z['moved_toward_reversal']+=v[15]>v[0]
            z['correct_winner_both']+=v[15]>0>v[0]
            z['changed_winner']+=table[0][2]!=table[1][2]
            for k,val in effects.items():z['positive_'+k]+=val>0
            z['positive_generated_kv']+=effects['generated_key']+effects['generated_value']>0
            changes=[v[t|2]-v[t] for t in v if not t&2]
            z['keys_sign_depends_on_others']+=min(changes)<0<max(changes)
    assert next(raw,None)is None
    assert all(str(sums[k])==prev['exact_total'][k] for k in names)
    assert panels['confirmed']['n']==len(preferred)
    print(dict(panels))
    c.save(p/'identical.json',dict(code=c.sha(__file__),parent=c.sha(p/'paths.json'),counts=panels))

if __name__=='__main__':
    assert __debug__
    run()
