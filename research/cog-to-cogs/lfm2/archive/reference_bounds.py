"""Exact ID reachability, a second implementation with all address choices.

Given an immutable doc, a fixed address and a desired emitted prefix,
the next observation g either triggers the switch or it does not. If it
does, all triggering observations give the exact same next state since
the update uses the emitted ID. If the required ID is among the trigger
IDs it cannot be emitted by bypass, and if outside them it cannot be
emitted by the switch. This partitions all 65536 possible proposals.
Only one successor state can survive at each prefix. Count both the
unchanged observation path and the existence of a path with >=1 override.
Any-address results use the reference in hindsight, solely for a bound.
"""
from collections import defaultdict,Counter
import sys
import re
from pathlib import Path
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reach import w,P,OP,vocab,normalize,SHORT

def examine(seq,doc,at,post):
    last=None
    active=None
    corrected=False
    touched=False
    for y in seq:
        locs=post.get(last,()) if active is None else active
        if len(locs)>1 and at in locs and any(doc[z]==y for z in locs):
            touched=True
            if doc[at]!=y:
                return False,corrected,touched
            same=[z for z in locs if doc[z]==y]
            corrected|=len(same)<len(locs)
            if len(same)==1:break
            active=[z+1 for z in same if z+1<len(doc)]
            at+=1
        elif active is not None:break
        last=y
    return True,corrected,touched

def report():
    lock=w.get(P/'counts.json')
    assert lock['records']==w.sha(P/'sealed.json') and lock['code']==w.sha(Path(__file__).with_name('reach.py'))
    assert all(w.sha(P/k)==h for k,h in w.get(P/'sealed.json').items())
    words=vocab()
    stream=iter(map(json.loads,(P/'ids').read_bytes().splitlines()))
    record=iter((OP/'cells-coqa.txt').read_text().splitlines())
    totals=defaultdict(Counter)
    for x in w.A.build.dataset(w.B,'validation'):
        doc=next(stream)
        story=x['story']
        starts=[m.start() for m in re.finditer(r'\w+|[^\w\s]',story)]
        marks=[k for k,wrd in enumerate(doc)for _ in words[wrd][1]]
        assert len(marks)==len(story.encode())
        post=defaultdict(list)
        for pos,a in enumerate(doc[:-1]):post[a].append(pos+1)
        mem=w.A.Evidence(story)
        for i,a in enumerate(x['answers']['input_text']):
            seq=next(stream)
            assert b''.join(words[k][1]for k in seq)==a.encode()
            _,s,u=map(int,next(record).split())
            base=starts[sum(map(len,mem.lines[:s]))+u]
            learned=marks[len(story[:base].encode())]
            possible,alt,touched=examine(seq,doc,learned,post)
            # An address outside the union could never be entered.
            options={z for y in seq[:-1]if len(post[y])>1 for z in post[y]}
            if learned not in options:assert possible and not alt and not touched
            any_at=any(p and u for p,u,_ in (examine(seq,doc,k,post) for k in options))
            assert not (possible and alt) or any_at
            for key in ('all','short'if normalize(a)in SHORT else 'content','later'if i else 'first'):
                z=totals[key]
                z['questions']+=1
                z['any_trigger_on_reference']+=touched
                z['any_local_repair']+=alt
                z['incompatible']+=not possible
                z['possible_repair_and_incompatible']+=not possible and alt
                z['entire_reference_with_a_repair']+=possible and alt
                z['entire_reference_with_a_repair_any_address']+=any_at
                z['could_never_enter_for_any_address']+=not options
    for k,v in totals.items():
        c=lock['counts'][k]
        assert (v['questions'],v['any_trigger_on_reference'],v['any_local_repair'],v['incompatible'])==(
            c['n'],c['hit'],c['alternate_can_be_repaired'],c['would_override_reference'])
    assert next(stream,None)is None and next(record,None)is None
    print(dict(totals))
    w.save(P/'bounds.json',dict(parent=w.sha(P/'counts.json'),code=w.sha(__file__),counts=totals))

if __name__=='__main__':
    assert __debug__
    report()
