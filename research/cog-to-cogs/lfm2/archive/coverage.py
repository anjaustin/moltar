"""Which side of MaxSim kept the changed evidence? No score changes.

The native sum reduces over the source before adding the query rows.
Number of distinct positions that ever win, what would survive using
only lexical question rows, and which query row is the best witness for
the edited source token if we instead reduce in the other direction.
Keep padding and special-token controls separate. No semantic label fit.
"""
from collections import defaultdict,Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence_loss import m,align

def run():
    d=m.HERE/'matches-01'
    assert all(m.sha(d/k)==h for k,h in m.get(d/'sealed.json').items())
    assert m.get(d/'retained.json')['findings']==m.sha(d/'findings.json')
    groups=defaultdict(dict)
    for line,row in zip((d/'pairs').read_text().splitlines(),m.lines(d/'raw'),strict=True):
        q,s=line.split('\t')
        if 'unknown' in s:continue
        form=s.split()[-1][:-1]
        groups[q,s.partition('.')[0]][form]=row
    indicators=defaultdict(Counter)
    best=defaultdict(Counter)
    collisions=Counter()
    for (q,d1),data in groups.items():
        a,b=data['correct'],data['reversed']
        assert a[0]==b[0] and a[1][:-1]==b[1][:-1] and len(a[1])==len(b[1])==32
        units=list(map(m.unit,a[0]))
        assert units[:2]==['<|startoftext|>','[Q] '] and ''.join(units[2:9])==q and units[8]=='?'
        assert units[9:]==['<|im_end|>']*23
        for tag,row in data.items():
            assert m.unit(row[1][-1])==' '+tag
        matrices=[]
        for item in (a,b):
            rows,rev=align(item)
            table=[dict(x)for x in rows]
            assert rev==[max(r[j]for r in table)for j in range(32)]
            matrices.append((rows,table))
        for name,indices in [('native',range(32)),('question',range(2,8)),('padding',range(9,32)),
                             ('subject',range(6,7)),('nonpadding',range(9))]:
            fwd=[]
            back=[]
            for tag,(rows,tab) in zip(('correct','reversed'),matrices,strict=True):
                fwd.append([rows[i][0]for i in indices])
                j=max(indices,key=lambda i:tab[i][31])
                best[name+'/'+tag][f'{j}:{units[j]}']+=1
                back.append([max(tab[i][k]for i in indices)for k in range(32)])
            z=indicators[name]
            z['n']+=1
            z['same_query_winners']+=fwd[0]==fwd[1]
            z['same_document_except_last']+=back[0][:-1]==back[1][:-1]
            z['qualifier_distinct']+=back[0][-1]!=back[1][-1]
            z['qualifier_higher_on_correct']+=back[0][-1]>back[1][-1]
            z['changed_similarities']+=sum(matrices[0][1][i][31]!=matrices[1][1][i][31]for i in indices)
            z['different_document_sum']+=sum(back[0])!=sum(back[1])
        visited={j for j,v in a[3]}
        collisions['distinct_doc_winners']+=len(visited)
        collisions['never_won']+=32-len(visited)
        collisions['changed_word_won']+=31 in visited
    assert len(groups)==8
    print('Winner coverage',collisions)
    for k,v in indicators.items():print(k,dict(v),dict(best[k+'/correct']),dict(best[k+'/reversed']))
    m.save(d/'coverage.json',dict(code=m.sha(__file__),source=m.sha(d/'retained.json'),groups=len(groups),
           rows=indicators,qualifier_matches=best,coverage=collisions))

if __name__=='__main__':
    assert __debug__
    run()
