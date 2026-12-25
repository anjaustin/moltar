"""Read-only position diagnostic on original CoQA answers. No model decoding.

RAW: keep all 7,983 single-reference sequences exactly as tokenized. One
document, the frozen vote's word start, unconditional agreement, no fixed
length. The answer is read only to test the ability to generate its IDs.

NODES: distinguish a source pointer at the opening vs. one at the token
after it. Also test an entry that accepts only a match to the *first*
emitted ID. Compare exact native IDs to removing one initial space byte
on document tokens just for that test. Later comparisons remain literal.

REFLECT: shift the pointer backward instead; count paths impossible after
an override, even when the hypothetical model already knows every ID.
Use a second description of the original rule as an internal control.

SYNTHESIZE: count compatible paths that admit a correction, incompatible
paths, and cases that can only pass through unchanged. These are not
prediction or accuracy figures. There is no fit, regrading or selection.
"""
from collections import defaultdict,Counter
from pathlib import Path
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reference_bounds import w,P,OP,vocab,normalize,SHORT,examine

def synchronized(seq,doc,selected,positions):
    # Only compare successors after seeing the same initial token.
    possible=False
    hit=False
    if not seq or selected not in positions:return True,False,False
    for required in seq[1:]:
        positions=[x+1 for x in positions if x+1<len(doc)]
        selected+=1
        if len(positions)<2 or selected not in positions:break
        matches=[x for x in positions if doc[x]==required]
        if not matches:break
        hit=True
        if selected not in matches:return False,possible,True
        possible|=len(matches)<len(positions)
        positions=matches
    return True,possible,hit

def run():
    root=w.get(P/'bounds.json')
    assert root['parent']==w.sha(P/'counts.json') and w.get(P/'counts.json')['records']==w.sha(P/'sealed.json')
    assert all(w.sha(P/k)==h for k,h in w.get(P/'sealed.json').items())
    assert all(w.sha(OP/k)==v for k,v in w.get(OP/'records.json').items())
    ids=iter(map(json.loads,(P/'ids').read_bytes().splitlines()))
    choices=iter((OP/'cells-coqa.txt').read_text().splitlines())
    words=vocab()
    counts=defaultdict(lambda:defaultdict(Counter))
    for row in w.A.build.dataset(w.B,'validation'):
        raw=row['story']
        doc=next(ids)
        pieces=[words[k][1]for k in doc]
        encoded=raw.encode()
        assert b''.join(pieces)==encoded
        memory=w.A.Evidence(raw)
        starts=[len(raw[:match.start()].encode())for match in re.finditer(r'\w+|[^\w\s]',raw)]
        post,occ,loose=defaultdict(list),defaultdict(list),defaultdict(list)
        locate=[]
        for j,b in enumerate(pieces):
            if j:post[doc[j-1]].append(j)
            occ[doc[j]].append(j)
            loose[b.removeprefix(b' ')].append(j)
            locate.extend([j]*len(b))
        for i,ref in enumerate(row['answers']['input_text']):
            seq=next(ids)
            assert b''.join(words[k][1]for k in seq)==ref.encode()
            _,s,u=map(int,next(choices).split())
            start=starts[sum(map(len,memory.lines[:s]))+u]
            at=locate[start]
            first=words[seq[0]][1]if seq else None
            exact=occ.get(seq[0],[])if seq else []
            tolerant=loose.get(first,[])
            labels=['all','short' if normalize(ref)in SHORT else 'content','first' if not i else 'later']
            if encoded[start:].startswith(ref.encode()) and ref:labels+=['literal_bytes_at_learned_start']
            if seq and at in exact:labels+=['first_id_same']
            if seq and at not in exact and at in tolerant:labels+=['first_id_differs_by_space']
            trials={k:examine(seq,doc,at+shift,post) for k,shift in [('original',0),('previous',-1),('next',1)]}
            trials['synchronized']=synchronized(seq,doc,at,exact)
            trials['synchronized_space']=synchronized(seq,doc,at,tolerant)
            if at in exact and trials['synchronized'][2]:
                assert trials['synchronized']==trials['next']
            for mode,(compatible,edit,read)in trials.items():
                for key in labels:
                    c=counts[key][mode]
                    c['questions']+=1
                    c['possible_with_repair']+=compatible and edit
                    c['compatible_only_without_repair']+=compatible and not edit
                    c['incompatible']+=not compatible
                    c['touched']+=read
    assert next(ids,None)is next(choices,None)is None
    for k,v in root['counts'].items():
        r=counts[k]['original']
        assert r['questions']==v['questions'] and r['incompatible']==v['incompatible']
        assert r['touched']==v['any_trigger_on_reference'] and r['possible_with_repair']==v['entire_reference_with_a_repair']
    for k,v in counts.items():
        print(k,v['original']['questions'],{m:(z['possible_with_repair'],z['incompatible']) for m,z in v.items()})
    w.save(P/'starts.json',dict(parent=w.sha(P/'bounds.json'),code=w.sha(__file__),counts=counts))

if __name__=='__main__':
    assert __debug__
    run()
