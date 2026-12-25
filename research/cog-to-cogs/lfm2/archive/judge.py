"""Recheck the original label source and prepare a separate, anonymous review."""
from pathlib import Path
import sys
import json
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch import HERE, SRC, B, plan, sha, get, save, design
sys.path.insert(0,str(SRC/'verification'))
from pieces import prompt

def vocab():
    p=HERE/'pieces.txt'
    assert sha(p)=='a2e7aafa3d7577eb5467f45391b01dd52995aa3065ebe7e574d4f82de86abf26'
    return {int(i):(int(e),bytes.fromhex(x)) for i,e,x in
            (line.split(' ')for line in p.read_text().splitlines())}

def decode(table,q,docs,r):
    p,ids,txt=r[-3:]
    c=dict(docs=docs,question=q)
    assert p[0]==1 and b''.join(table[i][1]for i in p[1:])==prompt(c,dict(passage_ids=range(len(docs)),history_ids=[]))
    assert ids[-1]==7 and [i for i in ids if table[i][0]]==[7]
    answer=b''.join(table[i][1]for i in ids[:-1])
    assert answer.hex()==txt
    return answer.decode()

def read():
    path=HERE/'branch'
    xs,blocks=plan()
    meta=get(path/'plan.json')
    assert meta['blocks']==blocks and meta['code']==sha(HERE/'branch.py')
    assert all(sha(path/k)==v for k,v in get(path/'sealed.json').items())
    table=vocab()
    single={}
    for j,block in enumerate(blocks):
        for (q,a,b),r in zip(block,map(json.loads,(path/f'{j}.jsonl').read_bytes().splitlines()),strict=True):
            reply=decode(table,q,[a,b] if b else [a],r)
            if not b:
                single[q,a]=reply
    assert len(single)==112
    sheet={}
    grades={}
    for row in xs:
        q=row['question']
        docs=row['docs']
        o=get(B/'relations/raw'/f"{row['i']}.json")[0]
        assert row['answer']==decode(table,q,docs,[o['prompt'],o['ids'],o['draft_hex']])
        old=design.literal(row,row['answer'])
        assert old is None or old==row['grade']
        for j,d in enumerate(docs):
            a=single[q,d]
            label=design.literal(row,a)
            item=dict(question=q,passages=docs,answer=a,mark=None)
            k=design.digest(item)
            if label is None:
                if k==row['key']:
                    label=row['grade']
                else:
                    sheet[k]=item
            grades[row['i'],j]=(label,k)
    return xs,single,sheet,grades

if __name__=='__main__':
    assert __debug__
    _,_,sheet,_=read()
    save(HERE/'branch/review.json',sheet)
    print('Review',len(sheet),sha(HERE/'branch/review.json'))
    print(Counter((r['question'],r['answer']) for k,r in sorted(sheet.items())))
