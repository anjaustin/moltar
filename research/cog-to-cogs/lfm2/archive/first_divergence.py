"""How early would a repair of a CoQA opening have to act?

RAW. Keep the sealed 500 complete baseline replies, their full source
positions, the original human answers and the three frozen alternatives.
No decoding, scoring change, fit or new prompt. The new computation only
tests necessary conditions on possible first edits.

NODES. For each possible fixed address in a story, trace the original
follow rule until the first proposed change or the natural end. Prior to
that change the observed greedy sequence is known. Later proposals on
an edited prefix are not inferred. A repair reaching the exact canonical
IDs has to make its first edit exactly at the first differing ID and emit
the reference ID. A normalized match has a weaker constraint: complete
words already followed by whitespace cannot be undone by any suffix.

REFLECT. Validate known first interventions of the address circuit and
verify the canonical necessary condition against full reference reachability
under arbitrary future proposals. The unaltered output is always available
by declining to intervene. Retain normalized and raw-ID comparisons
separately, including correct answers worded differently.

SYNTHESIZE. An oracle may choose any source position per question using
the answer. The remaining ceilings describe the edit interface on these
500 original generations. They are not forecasts or attainable scores.
"""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from first_qa import read,sha,get,save,HERE,B,P,vocab,w
from score_direct import normalize
from reference_bounds import examine

def interventions(g,doc,post):
    # Until entry every position is waiting. Addresses in one posting list
    # activate together the first time the greedy ID occurs in their list.
    # Those emitting the same ID as the greedy path then share a new pool.
    seen=set()
    for j in range(1,len(g)):
        prior=g[j-1]
        indexes=post.get(prior,())
        if prior in seen or len(indexes)<2 or all(doc[i]!=g[j]for i in indexes):continue
        seen.add(prior)
        pos=[(i,i)for i in indexes]
        for k in range(j,len(g)):
            keep=[(i,a)for i,a in pos if doc[i]==g[k]]
            if len(pos)<2 or not keep:break
            for i,a in pos:
                if doc[i]!=g[k]:yield a,(k,doc[i])
            pos=[(i+1,a)for i,a in keep if i+1<len(doc)]

def closed_prefix(ids,t):
    raw=b''.join(t[i][1] for i in ids)
    # A codepoint split at the end can be completed. An inner decoding
    # failure is disqualifying, but ignoring it is conservative here.
    text=raw.decode('utf-8',errors='ignore')
    return normalize(text[:max((i+1 for i,c in enumerate(text)if c.isspace()),default=0)]).split()

def run():
    d=HERE/'coqa-first-01'
    r=get(d/'results.json')
    assert r['capture']==sha(d/'sealed.json') and r['samples']==sha(d/'graded.json')
    assert all(sha(d/k)==s for k,s in get(d/'sealed.json')['files'].items())
    assert all(sha(P/k)==s for k,s in get(P/'sealed.json').items())
    t=vocab()
    sizes=defaultdict(list)
    stream=iter(read(P/'ids'))
    changes=[]
    totals=Counter()
    signals=Counter()
    for j,(row,view,(index,at,traces))in enumerate(zip(w.A.build.dataset(B,'validation'),
                                     get(d/'graded.json'),read(d/'raw'),strict=True)):
        assert j==index
        doc=next(stream)
        target=next(stream)+[7]
        for q in row['questions'][1:]:next(stream)
        ref=row['answers']['input_text'][0]
        assert b''.join(t[i][1]for i in target[:-1])==ref.encode()
        gold=normalize(ref).split()
        g=view['full']['ids']
        assert g==[v[0] for v in traces['full']]
        match=g==target
        exact=view['full']['exact']
        assert not match or exact
        post=defaultdict(list)
        for n in range(1,len(doc)):post[doc[n-1]].append(n)
        edits={}
        for loc,change in interventions(g,doc,post):
            assert loc not in edits
            edits[loc]=change
        original=view['follow']['edits']
        assert edits.get(at)==((original[0][0],original[0][2])if original else None)
        totals['questions']+=1
        totals['possible_addresses']+=len(doc)
        totals['literal_full']+=match
        totals['normalized_full']+=exact
        totals['at_least_one_address_can_change']+=bool(edits)
        totals['normalized_wrong_with_no_edit_available']+=not exact and not edits
        totals['normalized_wrong_even_with_best_of_four']+=not any(v['exact']for v in view.values())
        can_match=False
        if not match:
            k=next(k for k,(x,y)in enumerate(zip(g,target)) if x!=y)
            if not k:tag='first_id'
            elif g[k]==7:tag='early_end'
            elif target[k]==7:tag='more_text'
            else:tag='later_id'
            signals[tag]+=1
            locs=[i for i,edit in edits.items() if edit==(k,target[k])]
            totals['can_fix_first_id_difference_any_address']+=bool(locs)
            totals['can_fix_first_id_difference_learned_address']+=at in locs
            for i in locs:
                possible,repair,_=examine(target[:-1],doc,i,post)
                assert repair
                can_match|=possible
            if not exact:
                totals['normalized_miss_literal_first_diff_'+tag]+=1
        totals['could_match_literal_with_fix_any_address']+=can_match
        if view['follow']['ids']==target and not match:assert can_match
        if not exact:
            viable=False
            for k,v in set(edits.values()):
                prefix=closed_prefix(g[:k]+[v],t)
                if prefix==gold[:len(prefix)]:viable=True
            totals['normalized_miss_not_excluded_by_closed_words']+=viable
            assert not can_match or viable
            assert not view['follow']['exact'] or viable
        for name,v in view.items():
            sizes[name].append(len(v['ids'])-1)
            if not v['edits']:continue
            changes.append(dict(story=j,mode=name,question=row['questions'][0],reference=ref,
                          full=view['full']['text'],switched=v['text'],start=at,edits=v['edits'],
                          before=exact,after=v['exact'],f1_before=view['full']['f1'],f1_after=v['f1']))
    assert next(stream,None)is None and totals['questions']==500
    assert len(changes)==sum(v['changed']for v in r['results'].values())
    assert sum(signals.values())+totals['literal_full']==500
    totals['literal_ceiling']=totals['literal_full']+totals['could_match_literal_with_fix_any_address']
    totals['normalized_ceiling']=totals['normalized_full']+totals['normalized_miss_not_excluded_by_closed_words']
    lengths={k:dict(median=median(x),longest=max(x),total=sum(x)) for k,x in sizes.items()}
    print(totals,signals,lengths)
    save(d/'divergence.json',dict(source=sha(__file__),parent=sha(d/'results.json'),reference=sha(P/'bounds.json'),
                                 totals=totals,first_differences=signals,lengths=lengths,changes=changes))

if __name__=='__main__':
    assert __debug__
    run()
