"""Commit both proposals, then learn downstream arbitration, then freeze validation."""
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acquire
import arbitration as gates
import passage
from acquire import audit, capture, CUT, B, src, sha, load, save, old
import probes
from learn_choice import write_rows

RED = HERE.parent/'redteam'
ROOT = B/'lfm2-red-01'
TABLE = audit.native()
MATCH = old.previous.circuits(73)[0]


def programs():
    return {str(p.relative_to(src.SRC)):sha(p) for p in (
        *(HERE/k for k in ('acquire.py','prefix.py','arbitration.py','rail_study.py','mem.cpp',
                            'passage.py','PLAN.md')), RED/'independent.py', RED/'probes.py',
        RED/'challenge.py', src.SRC/'generation/pulse.py')}


def index(n,a,b):
    assert 0<=a<b<=n
    return a*n-a*(a-1)//2+b-a-1


def streams(folder,name):
    trace = (folder/(name+'.trace')).read_bytes()
    with (folder/(name+'.field')).open('rb') as f:
        for info in struct.iter_unpack(passage.TRACE,trace):
            n,a,b,v,c,d,u = info
            values = memoryview(f.read(4*n*(n+1))).cast('q')
            assert len(values)==n*(n+1)//2
            assert values[index(n,a,b)]==v and values[index(n,c,d)]==u and v>=u
            yield info,values
        assert f.read(1)==b''


def incumbent(doc,q,draft,pair,seq,weights,policy):
    if draft is None or None in pair:
        return None,None
    signal = probes.preference(pair,seq,TABLE,MATCH,policy)
    assert signal is not None
    entry = old.choose(old.net.Pool(doc,q,draft),(weights,weights)) if draft else None
    route = probes.gate(signal,entry)
    reply = draft[slice(*entry)] if route==2 else pair[route]
    return [route,entry],reply


def observe(info,values,doc,draft,action,answer):
    n,a,b,peak,_,_,runner = info
    assert n==len(doc)
    if action is None:
        return None
    proposal = doc[a:b]
    seen = int(bool(gates.occurs(draft,proposal)))
    locations = gates.occurs(doc,answer)
    scores = [values[index(n,j,j+len(answer))] for j in range(n) if locations>>j&1]
    rival = gates.maximum(scores)
    lead = gates.gap(peak,runner)
    delta = gates.gap(peak,rival) if rival is not None else None
    return [action[0],seen,int(answer==proposal),lead,delta]


def explain(phrase,readers,action):
    if action is None:
        return None
    route,addr = action
    return readers[route] if route<2 else phrase[slice(*addr)]


def calibration(prior,source):
    lock = old.previous.verify(prior,'prefix.json')
    assert lock['plan']==sha(HERE/'PLAN.md') and lock['cut']==CUT
    assert lock['code']==sha(HERE/'prefix.py') and lock['source']==capture.integrity()
    drafts,counters = acquire.recorded(source)
    readers = zip(*(audit.reader(prior/('prior-'+k+'.bin')) for k in ('full','answer')),strict=True)
    sample = []
    for i,(r,replies) in enumerate(zip(passage.observations('calibration'),readers,strict=True),CUT):
        doc,q = old.inputs(r)
        pair = [w if end else None for w,end in replies]
        seq = drafts.get(i)
        draft = audit.units(audit.decode(seq,TABLE)) if seq else None
        sample.append((doc,q,draft,pair,seq))
    return sample,lock,counters


def train(mem,replica,prior,source,dest):
    passage.compare(mem,replica)
    assert load(mem/'trained.json')['backend']=='switch' and load(replica/'trained.json')['backend']=='scalar'
    sample,reader,counts = calibration(prior,source)
    dest.mkdir()
    pins = dict(code=programs(),mem=sha(mem/'sealed.json'),replica=sha(replica/'sealed.json'),
                prior=sha(prior/'prefix.json'),source=sha(source/'sealed.json'))
    weights = old.weights(prior/'prior.weights')
    offered = []
    for i,(item,(info,values)) in enumerate(zip(sample,streams(mem,'calibration'),strict=True),CUT):
        doc,q,draft,pair,seq = item
        action,answer = incumbent(doc,q,draft,pair,seq,weights,reader['choices'])
        obs = observe(info,values,doc,draft,action,answer)
        offered.append([i,info[1:3],action,obs])
    write_rows(dest/'offers.jsonl',offered)
    save(dest/'proposals.json',dict(pins=pins,files={'offers.jsonl':sha(dest/'offers.jsonl')}))
    print('Before arbitration feedback',sha(dest/'proposals.json'),flush=True)
    # Only now join the last block's first-turn rewards to these proposals.
    tape = []
    stats = dict(cycled=0,both_readers_missed=0,both_missed_eligible=0)
    for row,item,(i,addr,action,obs) in zip(audit.coqa('train')[CUT:],sample,
                                            audit.rows(dest/'offers.jsonl'),strict=True):
        doc,_,draft,pair,_ = item
        target = row['answers']['input_text'][0]
        def reward(txt):
            if txt is None:
                return None
            normalized = src.normalize(' '.join(txt))
            exact = int(normalized==src.normalize(target))
            assert exact==audit.score(' '.join(txt),target)[0]
            return exact
        miss = all(t is not None and not reward(t) for t in pair)
        stats['cycled']+=None in pair
        stats['both_readers_missed']+=miss
        stats['both_missed_eligible']+=miss and obs is not None
        tape.append([i,obs,reward(explain(draft,pair,action)),reward(doc[slice(*addr)])])
    policy = gates.fit(tape)
    assert programs()==pins['code'] and sha(mem/'sealed.json')==pins['mem']
    old.previous.verify(dest,'proposals.json')
    write_rows(dest/'feedback.jsonl',tape)
    save(dest/'trained.json',dict(policy=policy,drafts=counts,coverage=stats,
        files={p.name:sha(p) for p in dest.iterdir()}))
    print('Calibration coverage',counts,stats,'frozen',sha(dest/'trained.json'),policy)


def swap(mem,items,pairs,dest):
    """Reverse the evaluation order; hold each MEM input fixed under a draft exchange."""
    vocab = load(dest/'lexicon')
    observations = passage.observations('external')
    alternate = {**pairs,**{j:i for i,j in pairs.items()}}
    order = sorted(alternate,reverse=True)
    passage.write_input(dest/'exchange.input',[observations[i] for i in order],vocab)
    subprocess.run([mem/'reader','read',dest/'exchange.input',dest/'exchange',mem/'weights'],check=True)
    assert all(items[i][1]==items[alternate[i]][1] for i in order)
    return alternate,order


def predict(inputs,mem,trained,dest):
    import shutil
    passage.receipt(mem)
    stages = passage.receipt(inputs)
    assert stages['sources']==passage.sources()
    assert sha(inputs/'sealed.json')==load(mem/'trained.json')['inputs']
    gateset = old.previous.verify(trained,'trained.json')
    pin = load(trained/'proposals.json')['pins']
    assert pin['code']==programs() and pin['mem']==sha(mem/'sealed.json')
    assert sha(ROOT/'sealed.json')=='c8293b2e6fa53c1aa0cd4995cecf1f61ebf1353ad1046608694734d9a8ee6b82'
    assert sha(RED/'external/committed.json')=='e8ba50e79c9a76254723a32d392c6a7622cc055431f9c2a1824fe7b2d5364895'
    assert sha(RED/'coqa/committed.json')=='8ba9033ee73dea7babc1dcab67bba16539696c7afe41472493d128f18fd4a4a7'
    weights = old.weights(capture.BASE/'intact.switch')
    policy = load(old.BOUNDS/'observed.json')['choices']
    dest.mkdir()
    shutil.copyfile(inputs/'lexicon',dest/'lexicon')
    for panel in ('coqa','external'):
        old.previous.verify(RED/panel,'committed.json')
        data,pairs = probes.inputs(ROOT if panel=='external' else None)
        previous = audit.rows(RED/panel/'decisions.jsonl')
        moves = []
        for i,(item,(info,values),(control,_),prior) in enumerate(zip(data,streams(mem,panel),
                streams(mem,panel+'-blind'),previous,strict=True)):
            doc,q,draft,pair,_,seq = item
            action,answer = incumbent(doc,q,draft,pair,seq,weights,policy)
            assert prior[0]==i and action==prior[2][0] and info[0]==control[0]
            obs = observe(info,values,doc,draft,action,answer)
            choices = gates.choices(gateset['policy'],obs)
            moves.append([i,info,control[1:3],action,obs,choices])
        write_rows(dest/(panel+'.jsonl'),moves)
        if pairs:
            alternate,order = swap(mem,data,pairs,dest)
            corners = {n:c[k][1:] for i,j,c in audit.rows(RED/panel/'cross.jsonl')
                       for n,k in [(i,4),(j,3)]}
            # Check byte-for-byte equality against the earlier score stream.
            offsets = [0]
            for _,(n,*_),*_ in moves:
                offsets.append(offsets[-1]+4*n*(n+1))
            exchanges = []
            with (mem/'external.field').open('rb') as f:
                for i,(info,values) in zip(order,streams(dest,'exchange'),strict=True):
                    j = alternate[i]
                    f.seek(offsets[i])
                    assert f.read(offsets[i+1]-offsets[i])==values.cast('B')
                    assert info==moves[i][1]
                    doc,q,_,pair,_,_ = data[i]
                    _,_,draft,_,_,seq = data[j]
                    action,answer = incumbent(doc,q,draft,pair,seq,weights,policy)
                    assert action==corners[i]
                    obs = observe(info,values,doc,draft,action,answer)
                    exchanges.append([i,j,len(values),action,obs,gates.choices(gateset['policy'],obs)])
            write_rows(dest/'exchange.jsonl',sorted(exchanges))
            print('Draft exchange:',len(exchanges),'directions, scores verified',sum(z[2] for z in exchanges))
    assert programs()==pin['code'] and gateset==old.previous.verify(trained,'trained.json')
    save(dest/'committed.json',dict(trained=sha(trained/'trained.json'),arms=gates.ARMS,
        files={p.name:passage.digest(p) for p in dest.iterdir()}))
    print('Committed before validation scoring:',sha(dest/'committed.json'))


if __name__=='__main__':
    assert __debug__
    {'train':train,'predict':predict}[sys.argv[1]](*map(Path,sys.argv[2:]))
