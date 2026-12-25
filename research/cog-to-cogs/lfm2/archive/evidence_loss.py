"""Finite distinctions in the original qualification trials; no model edits.

At each number of retained document tokens per query row, test whether the
ranked, unrounded native scores and indices for the two opposing instructions
are identical. Also test whether retaining one maximum in the other direction
per document position distinguishes them. No labels used to compute scores.
These are sufficiency checks on observations, not classifiers.
"""
from pathlib import Path
import sys
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import matches as m

def align(raw):
    q,d,s,w=raw
    docs=list(map(m.vector,d))
    out=[]
    for t,(row,value) in zip(q,w,strict=True):
        a=m.vector(t)
        scores=[m.f32(m.dot(a,b)*m.norm(b)) for b in docs]
        order=sorted(range(len(d)),key=lambda i:-scores[i])
        vals=[(i,m.f32(scores[i]*m.norm(a)))for i in order]
        assert vals[0]==(row,float.fromhex(value))
        out.append(vals)
    reverse=[max(dict(r)[j]for r in out)for j in range(len(d))]
    return out,reverse

def audit():
    p=m.HERE/'matches-01'
    assert all(m.sha(p/k)==v for k,v in m.get(p/'sealed.json').items())
    assert m.get(p/'findings.json')['capture']==m.sha(p/'sealed.json')
    rows=defaultdict(dict)
    for line,raw in zip((p/'pairs').read_text().splitlines(),m.lines(p/'raw'),strict=True):
        q,d=line.split('\t')
        if 'unknown' in d:continue
        rows[q,d.split('.')[0]][d.split()[-1]]=raw
    trials=[]
    same=Counter()
    r=Counter()
    for key,item in rows.items():
        a,b=item['correct.'],item['reversed.']
        assert len(a[1])==len(b[1])==32 and a[1][:-1]==b[1][:-1] and a[0]==b[0]
        x,rx=align(a)
        y,ry=align(b)
        d=next(k for k in range(1,33) if any(u[:k]!=v[:k]for u,v in zip(x,y,strict=True)))
        for k in range(1,33):
            equal=all(u[:k]==v[:k]for u,v in zip(x,y,strict=True))
            assert equal==(k<d)
            same[k]+=equal
        assert rx[:-1]==ry[:-1]
        r['changed_last_row_maximum']+=rx[-1]!=ry[-1]
        r['changed_reverse_sum']+=sum(rx)!=sum(ry)
        r['changed_integer_reverse_sum']+=round(sum(rx)*1e6)!=round(sum(ry)*1e6)
        trials.append(dict(query=key[0],timetable=key[1],first_difference=d,
                           correct=rx[-1],reversed=ry[-1]))
    print('Distinct pairs',len(rows),'still identical by k',same,'other direction',r)
    m.save(p/'retained.json',dict(findings=m.sha(p/'findings.json'),code=m.sha(__file__),
                                identical=same,reverse=r,rows=trials))

if __name__=='__main__':
    assert __debug__
    audit()
