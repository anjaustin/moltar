"""Finite limits on an extra permission bit, using only measured trajectories.

RAW: two natural runs of each live prompt. Each switched run made at most
one change. If refused, latch off for the rest of this response. A decision
made just before that change can realize either measured output.

NODES: partition by possible observations at first disagreement, from the
two candidates to their source positions, the emitted prefix, question and
native MaxSim scores. Also compare the original full text. At most one of
go/stop may be selected per observation. Count the best choice in hindsight,
and separately allow changes only in groups with no lost baseline answer.

REFLECT: Questions with an unchanged winner and replies that fail in both
arms count as failures if the baseline was wrong. Require the same byte
prefix and no further interventions. Tabulate when asking about different
subjects produced the same address on identical evidence. Neither an
address difference nor separable observations establish semantic correctness.

SYNTHESIZE: this is an upper bound for one extra permission bit over two
existing paths. It gives the auditor every grade. No training or new policy.
"""
from collections import defaultdict,Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import original,HERE,get,sha,save,parts,vocab,lines

def measure(folder):
    def read(path):return get(folder/path)
    report=read('results.json')
    assert sha(folder/'graded.json')==report['samples'] and sha(folder/'sealed.json')==report['capture']
    assert all(sha(folder/k)==v for k,v in read('sealed.json').items())
    device=read('freeze.json')['device']
    samples=read('graded.json')
    raw=lines(folder/'raw') if device=='host' else [z for k in range(0,208,16)for z in lines(folder/f'{k}.jsonl')]
    table=vocab()
    counts=Counter()
    errors=Counter()
    cases=defaultdict(lambda:defaultdict(Counter))
    answers=defaultdict(list)
    for r,tr,(panel,index,x,old)in zip(samples,raw,original(device),strict=True):
        assert (panel,index)==(r['panel'],r['index']) and tr[6]==old[0]
        base,branch=sorted(tr[-2:])
        assert old[1]==[a[0] for a in base[-1]]
        ids=[a[1]for a in branch[-1]]
        assert ids==r['ids'] and base[-1][-1][1]==ids[-1]==7
        changes=[(i,a,b) for i,(a,b,*_)in enumerate(branch[-1])if a!=b]
        assert len(changes)<=1 and bool(changes)==(ids!=old[1])
        before,after=r['before'],r['after']
        counts['n']+=1
        counts['before']+=before
        counts['after']+=after
        counts['either']+=before or after
        if not before and not after:errors[r['panel']+'/'+r['form']]+=1
        if panel!='fresh':
            answers[panel,r['form'],r['group']].append(r)
        if not changes:
            assert before==after
            counts['fixed_ok']+=before
            continue
        t,g,w=changes[0]
        assert ids[:t]==old[1][:t] and old[1][t]==g and w==ids[t] and tr[5]==r['address']
        source=r['address'][2]
        doc=list(parts(table,old[0],x['docs']))[source]
        start=r['address'][4]
        first=r['hits'][0]
        at=start+t-first
        assert doc[at]==w
        options=tuple((j,doc[j]) for j in range(t-first+1,len(doc))
                      if doc[j-(t-first+1):j]==ids[first-1:t])
        assert (at,w)in options and any(b==g for j,b in options)
        local=(g,w,at,first-t,options)
        emitted=(local,tuple(ids[:t]),x['question'])
        scored=(emitted,tuple(tr[4]),tuple(tr[5]))
        inputs=dict(always=(),tokens=(g,w),source_options=local,with_prefix_and_question=emitted,
                    with_native_scores_and_address=scored,
                    with_passage=(scored,x['docs'][source]),with_all=(scored,tuple(x['docs'])))
        for name,obs in inputs.items():
            c=cases[name][obs]
            c['n']+=1
            c['base']+=before
            c['follow']+=after
            c['gains']+=after and not before
            c['losses']+=before and not after
    stats={}
    for k,v in cases.items():
        assert sum(y['base']for y in v.values())+counts['fixed_ok']==counts['before']
        assert sum(y['follow']for y in v.values())+counts['fixed_ok']==counts['after']
        ceiling=counts['fixed_ok']+sum(max(y['base'],y['follow'])for y in v.values())
        protected=counts['before']+sum(y['gains']for y in v.values()if not y['losses'])
        stats[k]=dict(groups=len(v),conflicting=sum(bool(y['gains']and y['losses'])for y in v.values()),
                      max_correct=ceiling,max_correct_with_no_losses=protected,
                      incompatible_cost=counts['either']-ceiling)
        assert protected<=ceiling<=counts['either']
    assert stats['with_all']['max_correct']==counts['either']
    groups=defaultdict(Counter)
    for (tag,form,k),bundle in answers.items():
        assert len({tuple(q['docs'])for q in bundle})==1
        assert len({q['requested']for q in bundle})==len(bundle)
        unique=len({tuple(q['address'][2:4])for q in bundle})==len(bundle)
        for name in [tag+'/'+form,'distinct'if unique else 'collision']:
            y=groups[name]
            y['groups']+=1
            y['unique_addresses']+=unique
            y['total']+=len(bundle)
            y['addressed_correctly']+=sum(q['goal']==q['selected']for q in bundle)
            y['original']+=sum(q['before']for q in bundle)
            y['switched']+=sum(q['after']for q in bundle)
            y['lost']+=sum(q['before']and not q['after']for q in bundle)
            y['gained']+=sum(q['after']and not q['before']for q in bundle)
            y['all_correct']+=all(q['after']for q in bundle)
    print(device,counts,'failures on both:',errors)
    for k,v in stats.items():print(k,v)
    for k in ('distinct','collision'):print(k,groups[k])
    save(folder/'authority.json',dict(parent=sha(folder/'results.json'),code=sha(__file__),
        counts=counts,unrecoverable=errors,permissions=stats,subjects=groups))

if __name__=='__main__':
    assert __debug__
    for name in sys.argv[1:]:measure(HERE/name)
