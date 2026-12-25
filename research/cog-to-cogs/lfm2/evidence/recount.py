"""Portable ledger for the MEM experiment. No model code, datasets or network."""
from collections import Counter
from math import fsum
from pathlib import Path
from statistics import median_high
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
RED = HERE.parent/'redteam'
ARMS = ('incumbent','mem','learned','global','reverse','omission','blind')


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads,p.read_bytes().splitlines()))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(d,receipt):
    data = read(d/receipt)
    for k,h in data['files'].items():
        assert sha(d/k)==h,k
    return data


def key(obs,thresholds):
    route,seen,same,gap,other = obs
    assert route in (0,1,2) and seen in (0,1) and same in (0,1)
    assert gap>=0 and (other is None or other>=0) and (not same or other==0)
    return (route==2)+2*seen+4*(gap>thresholds[0])+8*(other is None or other>thresholds[1])


def fit(training):
    usable = [s for _,s,_,_ in training if s is not None and not s[2]]
    thresholds = [median_high(s[k] for s in usable if s[k] is not None) for k in (3,4)]
    counts = [[0,0] for _ in range(17)]
    for i,(j,s,x,y) in enumerate(training,5760):
        assert i==j and y in (0,1)
        if s is None:
            assert x is None
            continue
        assert x in (0,1) and (not s[2] or x==y)
        if x!=y:
            counts[key(s,thresholds)][y]+=1
            counts[-1][y]+=1
    return dict(counts=counts,thresholds=thresholds,lessons=len(training),disagreements=len(usable),
                policy=sum((b>a)<<i for i,(a,b) in enumerate(counts)),
                reverse=sum((a>b)<<i for i,(a,b) in enumerate(counts)))


def routes(policy,obs):
    a,b = policy['counts'][key(obs,policy['thresholds'])]
    left,right = policy['counts'][-1]
    switch = not obs[2]
    return [0,1,int(switch and b>a),int(switch and right>left),int(switch and a>b),
            int(switch and not obs[1]),2]


def original(panel):
    expected = {'coqa':'38c5e77619c24d6896c74878445fd3ac8f934af92ae250447e3999b0653d3e33',
                'external':'d05ec57281bd603cc14f9985b01d6f3a41c654ca20821f3b257755291d43bd91'}
    assert sha(RED/panel/'report.json')==expected[panel]
    check(RED/panel,'report.json')
    return [rows(RED/panel/(name+'.jsonl')) for name in ('decisions','grades','mixed','cross')]


def grade_old(a,g,arm=0):
    route = a[2][arm][0]
    return g[3][3+arm if route==2 else route]


def report(panel,actions,grades,trained,exchanges=None):
    decisions,archive,mixed,cross = original(panel)
    prior,levels,locations = {},{},{}
    results = {name:[] for name in (*ARMS,'filter')}
    for i,(choice,grade,a,g) in enumerate(zip(actions,grades,decisions,archive,strict=True)):
        j,info,blind,action,obs,take = choice
        n,l,r,score,u,v,runner = info
        h,rank,marks,flags = grade
        assert j==h==i==a[0]==g[0] and action==a[2][0] and action[0]==obs[0]
        assert 0<=l<r<=n and 0<=u<v<=n and (l,r)!=(u,v) and score>=runner
        assert obs[3]==score-runner and 0<=blind[0]<blind[1]<=n
        assert take==routes(trained,obs) and len(marks)==3
        assert len(flags)==5 and all(v in (0,1) for v in flags[:4]) and flags[4] in (None,0,1)
        assert marks[0][1:]==grade_old(a,g)[1:]
        assert all(0<=z[4]<=1 and (not z[1] or z[4]==1) and z[2]<=z[1] for z in marks)
        assert not obs[2] or marks[0]==marks[1]
        assert 0<=rank<=n*(n+1)//2 and (rank==1)==bool(marks[1][1])
        if g[2]:
            assert rank and flags[3]
        if flags[2]:
            assert g[3][0]==g[3][1]==g[3][3] and marks[0][1:]==g[3][0][1:]
        for name,which in zip(ARMS,take,strict=True):
            results[name].append(marks[which])
        results['filter'].append(grade_old(a,g,5))
        prior[i]=int(bool(g[2] or g[3][0][1] or g[3][1][1]))
        levels[i]=rank
        locations[i]=n
    size = len(actions)
    assert size==(500 if panel=='coqa' else 1787)
    panels = {}
    pairs = [(i,j) for i,j,_,_ in mixed]
    if pairs:
        ends = {j for i,j in pairs}
        panels['originals'] = sorted(set(range(size))-ends)
        panels['paired'] = [i for i,j in pairs]
        panels['extended'] = [j for i,j in pairs]
        panels['lost'] = [j for i,j,c,_ in mixed if c[0][1] and not c[-1][1]]
        panels['blocked'] = [j for j in panels['lost'] if not prior[j]]
        assert [len(z) for z in panels.values()]==[1000,787,787,113,64]
        panels['external'] = list(range(size))
    else:
        panels['coqa'] = list(range(size))
    blocks = {}
    old = results['incumbent']
    restore = {j:c[3][1] for _,j,c,_ in mixed}
    for name,indices in panels.items():
        scores = {}
        for arm,out in results.items():
            scores[arm]=dict(exact=sum(out[i][1] for i in indices),first=sum(out[i][2] for i in indices),
                literal=sum(out[i][3] for i in indices),f1=fsum(out[i][4] for i in indices)/len(indices),
                gained=sum(out[i][1] and not old[i][1] for i in indices),
                lost=sum(old[i][1] and not out[i][1] for i in indices),
                exclusive=sum(out[i][5] for i in indices))
        rank = {str(k):sum(0<levels[i]<=k for i in indices) for k in (1,2,4,8,16,32,64,128)}
        flags = Counter()
        cells = [Counter() for _ in range(16)]
        for i in indices:
            passage,draft,unanimous,draft_exact,previous = grades[i][3]
            assert (previous is not None)==(i in restore)
            same = actions[i][4][2]
            new = results['mem'][i]
            flags['literal_passage']+=passage
            flags['literal_draft']+=draft
            flags['normalized_draft']+=draft_exact
            flags['same_old_three']+=unanimous
            flags['wrong_old_three']+=unanimous and not old[i][1]
            flags['exclusive_old_three']+=unanimous and old[i][5]
            flags['wrong_old_three_mem_right']+=unanimous and not old[i][1] and new[1]
            flags['agree']+=same
            flags['wrong_agree']+=same and not old[i][1]
            flags['exclusive_agree']+=same and old[i][5]
            flags['mem_only_wrong_draft']+=new[1] and not draft_exact
            flags['blind_moves']+=actions[i][1][1:3]!=actions[i][2]
            flags['switched_both_wrong']+=actions[i][5][2] and not old[i][1] and not new[1]
            if not same:
                group = key(actions[i][4],trained['thresholds'])
                cells[group].update(n=1,incumbent_only=int(old[i][1] and not new[1]),
                                    mem_only=int(new[1] and not old[i][1]),
                                    selected=actions[i][5][2])
            if i in restore:
                flags['restore_draft']+=restore[i]
                flags['previous_reply_absent']+=not previous
                flags['replacement_reference']+=not previous and draft_exact
        blocks[name] = dict(n=len(indices),scores=scores,top=rank,diagnostics=flags,cells=cells,
            available=sum(levels[i]>0 for i in indices),
            either=sum(old[i][1] or results['mem'][i][1] for i in indices),
            switches=sum(actions[i][5][2] for i in indices),
            disagreement=sum(not actions[i][4][2] for i in indices),
            intervals=sum(locations[i]*(locations[i]+1)//2 for i in indices))
    if not pairs:
        assert blocks['coqa']['scores']['incumbent']['exact']==189
        return dict(panels=blocks)
    both = {}
    blocked = set(panels['blocked'])
    lost = set(panels['lost'])
    for name,out in results.items():
        cells = Counter()
        for i,j in pairs:
            before = old[i][1] & old[j][1]
            after = out[i][1] & out[j][1]
            cells['both']+=after
            cells['retained']+=before & after
            cells['new']+=after and not before
            cells['lost']+=before and not after
            cells['from_blocked']+=(j in blocked and after)
            cells['from_113']+=(j in lost and after)
            cells['broken']+=out[i][1] and not out[j][1]
            cells['repaired']+=out[j][1] and not out[i][1]
            cells['changed']+=out[i][0]!=out[j][0]
            cells['first_both']+=out[i][2] and out[j][2]
            cells['literal_both']+=out[i][3] and out[j][3]
            cells['lost_vs_filter']+=results['filter'][i][1] and results['filter'][j][1] and not after
            cells['new_vs_filter']+=after and not (results['filter'][i][1] and results['filter'][j][1])
        assert cells['both']==cells['retained']+cells['new'] and cells['retained']+cells['lost']==189
        both[name]=cells
    assert both['incumbent']['both']==189 and both['filter']['both']==197
    oracle = {}
    for name,criterion in [('proposed',lambda k: old[k][1] or results['mem'][k][1]),
                           ('all_positions',lambda k: old[k][1] or levels[k]>0)]:
        oracle[name]=sum(bool(criterion(i) and criterion(j)) for i,j in pairs)
    swapped = Counter()
    alternate = {k:(partner,c[bit][1:]) for i,j,c in cross for k,partner,bit in [(i,j,4),(j,i,3)]}
    assert [e[0] for e in exchanges]==sorted(alternate)
    for i,j,total,action,obs,choice in exchanges:
        assert alternate[i]==(j,action) and choice==routes(trained,obs)
        assert total==locations[i]*(locations[i]+1)//2 and obs[3]==actions[i][4][3] and obs[0]==action[0]
        swapped['directions']+=1
        swapped['positions']+=total
        swapped['observation_changed']+=obs!=actions[i][4]
        swapped['switch_changed']+=choice[2]!=actions[i][5][2]
        swapped['seen_changed']+=obs[1]!=actions[i][4][1]
        swapped['same_rival_new_switch']+=obs[1]!=actions[i][4][1] and (
            obs[0]==actions[i][4][0] and obs[2:]==actions[i][4][2:] and choice[2]!=actions[i][5][2])
    return dict(panels=blocks,both=both,hindsight=oracle,exchange=swapped,
                strict=bool(both['learned']['from_blocked'] and not both['learned']['lost']))


def upstream(folder,trained):
    pins = read(folder/'proposals.json')['pins']
    for name,label in [('mem','mem'),('scalar','replica'),('prefix','prior'),('native','source')]:
        assert sha(folder/(name+'.json'))==pins[label]
    draft = read(folder/'native.json')
    setup = read(folder/'native_setup.json')
    assert draft['files']['setup.json']==sha(folder/'native_setup.json')
    assert setup['program']==sha(HERE/'acquire.py') and setup['plan']==sha(HERE/'PLAN.md')
    assert setup['excluded']==trained['drafts']['omitted']==[6734]
    assert setup['rows']==draft['counts']['requested']==1438
    assert all(trained['drafts'][k]==v for k,v in draft['counts'].items())
    copy = read(folder/'prefix.json')
    assert copy['code']==sha(HERE/'prefix.py') and copy['plan']==setup['plan']
    assert copy['cut']==setup['cut']==5760 and copy['turns']==86773
    assert sum(copy['cycles'].values())==trained['coverage']['cycled']
    data = read(folder/'inputs.json')
    assert setup['locks']==copy['source']==data['sources']['parent']
    assert all(sha(HERE.parents[1]/k)==h for k,h in data['sources']['code'].items())
    left,right = (read(folder/(name+'.json')) for name in ('mem','scalar'))
    assert left['sizes']==right['sizes']
    for k,v in left['files'].items():
        if k not in ('reader','trained.json'):
            assert right['files'][k]==v
    for name,model,backend in [('mem',left,'switch'),('scalar',right,'scalar')]:
        path = folder/(name+'_training.json')
        assert sha(path)==model['files']['trained.json']
        config = read(path)
        assert config['backend']==backend and config['inputs']==sha(folder/'inputs.json')
        assert all(model['files'][k]==h for k,h in config['files'].items())
        assert config['training']['turns']==copy['cut']
        assert config['training']['updates']+config['training']['correct']==config['training']['available']
    return left['sizes']


def verify(folder):
    info = check(folder,'results.json')
    assert all(sha(HERE/k)==h for k,h in info['code'].items())
    assert all(sha(HERE.parents[1]/k)==h for k,h in read(folder/'proposals.json')['pins']['code'].items())
    trained = check(folder,'trained.json')
    sizes = upstream(folder,trained)
    check(folder,'proposals.json')
    training = rows(folder/'feedback.jsonl')
    assert len(training)==1439 and fit(training)==trained['policy']
    for (i,_,action,s),(j,obs,_,_) in zip(rows(folder/'offers.jsonl'),training,strict=True):
        assert i==j and s==obs and (s is None)==(action is None)
    decision = read(folder/'committed.json')
    assert decision['arms']==list(ARMS) and decision['trained']==sha(folder/'trained.json')
    for k in ('coqa.jsonl','external.jsonl','exchange.jsonl'):
        assert sha(folder/k)==decision['files'][k]
    for name in ('coqa','external'):
        result = report(name,rows(folder/(name+'.jsonl')),rows(folder/(name+'.grades')),
                        trained['policy'],rows(folder/'exchange.jsonl') if name=='external' else None)
        assert result==info['report'][name]
        assert sizes[name]==sizes[name+'-blind']==result['panels'][name]['intervals']
        for panel,block in result['panels'].items():
            print(panel,block['n'],{k:v['exact'] for k,v in block['scores'].items()})
        if 'both' in result:
            print('Both versions:',{k:v['both'] for k,v in result['both'].items()})
            print('Learned:',dict(result['both']['learned']),'strict pass:',result['strict'])
            print('Blocked ranks:',result['panels']['blocked']['top'])
            print('Draft exchange:',dict(result['exchange']))


if __name__=='__main__':
    assert __debug__
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'record')
