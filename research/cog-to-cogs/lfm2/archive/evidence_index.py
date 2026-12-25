"""Read-only verification of the transfer experiment, with optional first seal.

Run from the repository root with wikitext2/env/bin/python -IB.
Only 'record' creates evidence.json; the default operation rechecks it.
"""
from pathlib import Path
import sys
import json
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import HERE,SRC,B,GEN,COL,LAB,original,get,sha,save,validate,verify
from compare_panels import load,questions

def inspect_capture(path,manifest,base=None):
    f=get(path/manifest)
    for k,v in f.get('files',f).items():
        assert sha((base or path)/k)==v,(path,manifest,k)

def derive():
    base=verify(HERE/'run')
    assert all(sha(LAB/n)==v for n,v in base['models'].items())
    assert all(sha(LAB/'native-build/bin'/k)==v for k,v in base['libs'].items())
    for name in ('train','cells','lfm','native'):
        inspect_capture(HERE/'run',name+'.json',HERE/'run'/name)
    for name in ['opening','alignment']:inspect_capture(HERE/name,'records.json')
    for name in ('branch','follow','together','matches-01','margin-01','carry-01','arm-build-01','mac-build-01',
                 'reference-01','coqa-first-01','nearest-01','merge-01','address-01','coqa-bound-01','whole-01'):
        inspect_capture(HERE/name,'sealed.json')
        if (HERE/name/'graded.lock').is_file():inspect_capture(HERE/name,'graded.lock')
    for k,h in get(HERE/'branch/grades.lock').items():
        assert sha((HERE if k.endswith('.py')else HERE/'branch')/k)==h
    for name,file in [('recomputed','checked.json'),('replayed-follow','verified.json')]:
        inspect_capture(HERE/name,file)
    assert get(HERE/'recomputed/inputs.json')['receipt']==sha(HERE/'together/sealed.json')
    assert get(HERE/'replayed-follow/inputs.json')['sources']['follow']==sha(HERE/'follow/sealed.json')
    novel=get(HERE/'recomputed/checked.json')['novel']
    more=get(HERE/'replayed-follow/inputs.json')['novel']
    assert novel==get(HERE/'together/sealed.json')['new_steps'] and more==get(HERE/'follow/sealed.json')['new']
    stats=get(HERE/'joint.json')
    assert stats['code']==sha(HERE/'compare_panels.py')
    assert set(stats['sources'])=={'follow','together'}
    programs={}
    related={}
    ref=HERE/'reference-01'
    for output,parent,key in [('counts.json','sealed.json','records'),('bounds.json','counts.json','parent'),
                              ('starts.json','bounds.json','parent')]:
        assert get(ref/output)[key]==sha(ref/parent)
    qa=HERE/'coqa-first-01'
    assert all(sha(p)==h for p,h in get(qa/'freeze.json')['sources'].items())
    assert get(qa/'freeze.json')['checkpoint']==sha(B/'direct-02/train/full.model')
    q=get(qa/'results.json')
    assert q['samples']==sha(qa/'graded.json') and q['capture']==sha(qa/'sealed.json')
    assert q['source']==sha(HERE/'score_first.py')
    answers=get(qa/'graded.json')
    assert len(answers)==500 and sum(v['end']for v in q['results'].values())==get(qa/'sealed.json')['counts']['natural']
    for arm,m in q['results'].items():
        assert m['n']==m['end']==500 and sum(x[arm]['exact']for x in answers)==m['exact']
        assert sum(x[arm]['ids']!=x['full']['ids']for x in answers)==m['changed']
    programs['coqa_first']={k:(v['exact'],v['changed'],v['end'])for k,v in q['results'].items()}
    v=get(qa/'divergence.json')
    assert v['parent']==sha(qa/'results.json') and v['source']==sha(HERE/'first_divergence.py')
    assert v['reference']==sha(ref/'bounds.json')
    assert v['totals']['normalized_full']==q['results']['full']['exact']
    assert len(v['changes'])==sum(z['changed']for z in q['results'].values())
    tests=get(ref/'first_controls.json')
    assert all(sha(HERE/k/'results.json')==h for k,h in tests['parents'].items())
    assert tests['test']==v['source'] and tests['code']==sha(HERE/'first_controls.py')
    for name,program,field in [('address-01','address_review','sources'),('coqa-bound-01','first_ceiling','code'),
                               ('whole-01','whole_score','pins')]:
        d=HERE/name
        assert all(sha(k)==s for k,s in get(d/'freeze.json')[field].items())
        receipt=get(d/'results.json')
        assert receipt['parent' if name=='whole-01' else 'capture']==sha(d/'sealed.json')
        assert receipt['source']==sha(HERE/(program+'.py'))
    d=HERE/'address-01'
    addr=get(d/'results.json')
    assert addr['judgments']==sha(d/'judgments.json') and get(d/'judgments.json')['sheet']==sha(d/'review.json')
    assert addr['parent']==sha(HERE/'mac-build-01/authority.json')
    a=addr['summary']['all']
    assert a['questions']==a['permission']+len(addr['witnesses'])==996
    assert a['all_positions']==a['permission']+sum(bool(x['literal']or x['qualified']) for x in addr['witnesses'].values())
    programs['host_hindsight']=a
    d=HERE/'coqa-bound-01'
    maxmatch=get(d/'results.json')
    assert maxmatch['solved_before']==q['results']['full']['exact']
    assert maxmatch['counts']['remaining']==get(d/'sealed.json')['counts']['natural']
    assert maxmatch['ceiling']==maxmatch['solved_before']+len({k for k,*_ in maxmatch['new']})
    programs['coqa_hindsight']={k:maxmatch[k]for k in ('ceiling','solved_before','counts')}
    d=HERE/'whole-01'
    both=get(d/'results.json')
    assert len(both['shifts'])==500
    assert both['shifts'][0][1]==both['summary']['witness']['exact']
    assert max(k[1] for k in both['shifts'][1:])==both['controls']['exact']['maximum']
    pair=get(d/'paired.json')
    assert pair['parent']==sha(d/'results.json') and pair['source']==sha(HERE/'whole_pairs.py')
    assert pair['counts']['all']['n']==pair['counts']['fresh']['n']+pair['counts']['repeated']['n']==500
    programs['whole_answers']={k:(r['exact'],r['f1']) for k,r in both['summary'].items()}
    mix=HERE/'merge-01'
    assert all(sha(k)==s for k,s in get(mix/'freeze.json')['code'].items())
    combo=get(mix/'results.json')
    assert combo['capture']==sha(mix/'sealed.json') and combo['source']==sha(HERE/'joint.json')
    assert combo['code']==sha(HERE/'merge_grades.py')
    alt=get(mix/'disagreement.json')
    assert alt['code']==sha(HERE/'at_disagreement.py') and alt['parent']==sha(mix/'results.json')
    programs['replay']={mode:v['correct'] for mode,v in alt['modes'].items()}
    for mode,c in combo['summary']['all'].items():
        assert c['n']==1868 and c['correct']==stats['stats']['all']['full']['correct']+c['gain_vs_full']-c['loss_vs_full']
    for name,key in [('early','event'),('edit','edit')]:
        assert combo['summary']['all'][key]['correct']==programs['replay'][name]
    assert get(HERE/'together/judgments.json')['code']==sha(HERE/'mark_together.py')
    for name in ('follow','together'):
        rows,tiers=load(HERE/name)
        assert stats['sources'][name]==sha(HERE/name/'results.json')
        for p in ('order','time','route','repetition'):
            for k,v in tiers['summary'][p].items():
                for key in ('both','correct','pairs'):
                    assert stats['stats'][p][k][key]==v[key]
        modes=('follow','opening','unconfirmed','first')if name=='follow'else ('together','inverted','separate')
        programs[name]=dict(questions=len(rows),policies=modes,
          natural=sum(r[k]['ids'][-1]==7 for r in rows.values()for k in modes),
          decisions=sum(len(r[k]['ids']) for r in rows.values()for k in modes),
          recomputed=more if name=='follow'else novel)
        assert programs[name]['decisions']==get(HERE/name/'sealed.json')['counts']['decisions']
    src=get(HERE/'standalone.json')
    assert all(sha(SRC/k)==v for k,v in src['sources'].items())
    for name,field in [('deep_sea','wins'),('memory_len','correct')]:
        for mode,arm in get(SRC/name/'results.json')['arms'].items():
            right,episodes,passed,n=src['checks'][name][mode]
            totals=arm['totals']
            assert len(arm['rows'])==n and sum(x[field]for x in arm['rows'])==totals[field]==right
            assert passed==totals['passed'] and episodes==10000*n
    wrong=get(SRC/'bsuite_redteam/deep_sea.json')['cases']
    assert len(wrong)==295 and all(r['wrong_wins']==[1]+[0]*11 for r in wrong)
    assert all(r['cut']['blocked_first']==r['cut']['linked_first']+1 for r in wrong)
    for k,v in get(SRC/'pathways/results.json')['panels'].items():
        if k in src['checks']['pathways']:assert src['checks']['pathways'][k]==v['status']
    def bin_counts(s):return [s['correct_size'],s['correct_size_wrong_rule'],s['exact']]
    census=get(SRC/'state-discovery/results.json')['census']['scores']
    assert [bin_counts(v) for v in census[-2:]]==src['checks']['discovery']
    assert census[-1]['heldout_errors']==0 and census[-1]['heldout']==3652352
    z=get(SRC/'sets/results.json')
    free=[r for trial in z['free'].values()for k,r in trial.items()if k.startswith(('growing','fixed'))]
    assert [len(free),sum(t['status']['end']for t in free),sum(t['exact_body']for t in free),
            z['forced']['loss']['unseen_pair_new']['growing_vs_fixed']['bits_saved']]==src['checks']['sets']
    f=get(SRC/'semantic/feedback/results.json')['g0']['both']
    assert f['local'][4]==f['adaptive_max'][4]==192 and f['fixed_max'][4]==144
    assert f['reads_to_proof']['local']==930 and f['reads_to_proof']['fixed_min']==1154
    inventory={(x['question'],*x['docs'])for k,x in questions()}
    assert len(inventory)==1868
    controls=get(HERE/'cross-live.json')
    for name,tag in (('arm-build-01','phone'),('mac-build-01','host')):
        d=HERE/name
        meta=validate(d)
        assert meta['device']==tag
        receipt=sha(d/'results.json')
        assert controls['receipts'][name]==receipt
        assert get(d/'qualified.json')['parent']==receipt
        assert get(d/'proximity.json')['parent']==receipt
        assert get(d/'authority.json')['parent']==receipt
        assert get(HERE/'matches-01'/(name+'.json'))['results']==receipt
        detail=get(d/'delay.json')
        r=get(d/'results.json')
        assert detail['parent']==receipt and r['samples']==sha(d/'graded.json')
        assert sha(d/'sealed.json')==r['capture']
        assert r['check']==sha(HERE/'check_live.py')
        cases=list(original(tag))
        related[tag]={(x['question'],*x['docs'])for _,_,x,rec in cases}
        assert not (inventory&related[tag]) and len(related[tag])==len(cases)
        observed=Counter()
        for a in get(d/'graded.json'):
            x,y=a['before'],a['after']
            assert type(x)==type(y)==bool and a['ids'][-1]==7
            for k,v in dict(questions=1,base=x,switch=y,gain=y and not x,lose=x and not y,
                            changed=a['switched']!=a['base'],changed_tokens=len(a['changes'])).items():
                observed[k]+=v
        assert all(r['stats']['all'][k]==v for k,v in observed.items())
        programs[tag]=dict(totals=r['stats']['all'],medians_ns=r['median_ns'],natural=2*detail['stats']['all']['identical_ends'])
    assert related['phone']<related['host']
    numeric=HERE/'nearest-01'
    assert get(numeric/'results.json')['host']==sha(HERE/'mac-build-01/results.json')
    assert get(numeric/'results.json')['capture']==sha(numeric/'sealed.json')
    assert get(numeric/'results.json')['code']==sha(HERE/'nearest_control.py')
    phone=HERE/'arm-build-01'
    clean=get(phone/'cleanup.json')
    assert clean['absent'] and not (phone/'owner.json').exists()
    assert all(clean['before'][k]==clean['after'][k] for k in ('identity','config','links','names'))
    assert clean['removed']==get(phone/'freeze.json')['staged']
    for f in ('matches-01/findings.json','margin-01/results.json','carry-01/results.json'):
        k=HERE/f
        assert get(k)['capture']==sha(k.parent/'sealed.json')
    assert get(HERE/'carry-01/paths.json')['scores']==sha(HERE/'carry-01/results.json')
    assert get(HERE/'matches-01/retained.json')['findings']==sha(HERE/'matches-01/findings.json')
    assert get(HERE/'carry-01/identical.json')['parent']==sha(HERE/'carry-01/paths.json')
    assert get(HERE/'matches-01/coverage.json')['source']==sha(HERE/'matches-01/retained.json')
    for name,source in [('reference-01/counts','reach'),('reference-01/bounds','reference_bounds'),
         ('reference-01/starts','start_position'),('matches-01/coverage','coverage'),('carry-01/identical','identical'),
         ('matches-01/retained','evidence_loss'),('carry-01/paths','paths'),('cross-live','cross_live'),
         ('arm-build-01/authority','authority'),('mac-build-01/authority','authority')]:
        assert get(HERE/(name+'.json'))['code']==sha(HERE/(source+'.py'))
    frozen={}
    for k in ['meta-plasticity/document/rails/results.json','bsuite_redteam/deep_sea.json',
              'integration/dialogue/direct/aligned-results.json','integration/dialogue/direct/minimum/results.json',
              'integration/dialogue/direct/minimum/handset/results.json','integration/dialogue/direct/minimum/handset/access/results.json',
              'integration/dialogue/direct/minimum/handset/access/views.json','integration/dialogue/direct/minimum/handset/access/rails.json',
              'relations/turns.jsonl','relations/transfer.jsonl','challenge/cases.jsonl','challenge/labels.jsonl']:
        frozen[k]=sha(SRC/k)
    def keys(p):return {str(x.relative_to(HERE)):sha(x)for x in p}
    results=keys(p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.json','.lock') and
                 not p.name=='evidence.json' and len(p.relative_to(HERE).parts)<=2)
    code=keys(p for p in HERE.iterdir()if p.is_file() and p.suffix in ('.py','.c','.cpp'))
    return dict(scope='Development; repeated and matched observations. Phone is a subset of host.',
                guide=sha(HERE/'README.md'),
                models=base['models'],opening_checkpoint=sha(B/'direct-02/train/full.model'),
                standalone={**src['sources'],**frozen},programs=programs,summaries=results,sources=code)

if __name__=='__main__':
    assert __debug__
    output=derive()
    p=HERE/'evidence.json'
    if sys.argv[1:]==['record']:save(p,output)
    assert get(p)==json.loads(json.dumps(output))
    print('Verified',sha(p),len(output['sources']),'program files,',len(output['summaries']),'records.')
    for name,r in output['programs'].items():print(name,r)
