"""Independent raw replay of the arbitration evidence and postcommitment grades."""
from ast import literal_eval
from collections import Counter
from pathlib import Path
import codecs
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recount as ledger
import capacity
import extension
import arbitration as switches
sys.path.insert(0,str(ledger.RED))
import forensics
import independent as raw
from independent import read, rows, sha


def ranking(doc,targets,offsets,field):
    # Locate normalized answers by matching only surviving words, then
    # expand over every possible adjacent run of erased punctuation/articles.
    words = [raw.clean(w) for w in doc]
    assert all(len(w.split())<=1 for w in words)
    active = [i for i,w in enumerate(words) if w]
    surviving = [words[k] for k in active]
    positions = [-1,*active,len(doc)]
    def indices():
        for t in set(map(raw.clean,targets)):
            seq = t.split()
            for j in range(len(active)-len(seq)+1):
                if seq!=surviving[j:j+len(seq)]:
                    continue
                for a in range(positions[j]+1,positions[j+1]+1):
                    for b in range(max(a,positions[j+len(seq)])+1,positions[j+len(seq)+1]+1):
                        assert raw.clean(' '.join(doc[a:b]))==t
                        yield offsets[a]+b-a-1
    valid = set(indices())
    if not valid:
        return 0
    peak = max(field[k] for k in valid)
    earliest = min(k for k in valid if field[k]==peak)
    return 1+sum(v>peak for v in field)+field[:earliest].count(peak)


def field_rows(mem,name):
    trace = struct.iter_unpack('<3IqIIq',(mem/(name+'.trace')).read_bytes())
    with (mem/(name+'.field')).open('rb') as f:
        for entry in trace:
            n = entry[0]
            field = list(memoryview(f.read(n*(n+1)*4)).cast('q'))
            offsets = [0]
            for k in range(n,0,-1):
                offsets.append(offsets[-1]+k)
            assert len(field)==offsets[-1]
            yield entry,offsets,field
        assert f.read(1)==b''


def observation(doc,q,draft,pair,arrays,bank,policy):
    info,offsets,field = arrays
    n,a,b,top,_,_,runner = info
    assert n==len(doc)
    proposal = doc[a:b]
    if draft is None or None in pair:
        return None,None,None,proposal
    full,prior,_,_ = forensics.resolve(doc,q,draft,pair,bank,Counter(),policy)
    _,route,ptr = full
    matches = [field[offsets[j]+len(prior)-1] for j in range(n) if doc[j:j+len(prior)]==prior]
    signals = [route,int(raw.available(draft,proposal)),int(prior==proposal),
               top-runner,top-max(matches) if matches else None]
    return [route,ptr],signals,prior,proposal


def prior_fit(data,root,lock,table,drafts):
    live,total,stats = Counter(),Counter(),Counter()
    counts = [[0,0] for _ in range(12)]
    turns = raw.commitments(data,'train')
    for i,row in enumerate(data[:lock['cut']]):
        pair = next(turns)
        target = row['answers']['input_text'][0]
        correct = [end*raw.score(' '.join(w),target)[0] for w,end in pair]
        take = all(end for _,end in pair) and sum(correct)==1
        assert take==(i in drafts)
        if not take:
            continue
        draft = raw.units(raw.decode(drafts[i],table))
        q = raw.units(row['questions'][0])
        x,y = [w for w,_ in pair]
        seen = raw.available(draft,x)+2*raw.available(draft,y)
        address = 3*seen+(len(x)<len(y))+2*(len(x)>len(y))
        counts[address][correct[1]]+=1
        offers = list(raw.spans(raw.units(row['story']),draft))
        pick = raw.select(q,draft,offers,live)
        matches = [k for k,(a,b,_) in enumerate(offers) if draft[a:b]==raw.units(target)]
        stats.update(turns=1,options=len(offers),available=int(bool(matches)))
        if matches and pick not in matches:
            live.update(raw.addresses(q,draft,offers[matches[0]]))
            live.subtract(raw.addresses(q,draft,offers[pick]))
            stats['updates']+=1
        total.update(live)
    assert stats['turns']==lock['drafts'] and counts==lock['counts']['joint']
    assert [int(b>a) for a,b in counts]==lock['choices']['joint']
    assert sorted([repr(k),v] for k,v in total.items() if v)==rows(root/'prior.weights')
    stats['nonzero']=sum(map(bool,total.values()))
    return stats


def prefix(root,source,mem,folder,table):
    train = raw.coqa('train')
    assert sha(root/'prefix.json')==sha(folder/'prefix.json')
    assert sha(source/'sealed.json')==sha(folder/'native.json')
    lock = ledger.check(root,'prefix.json')
    seal = ledger.check(source,'sealed.json')
    cut = lock['cut']
    for arm in ('full','answer'):
        for ext in ('.bin','.credit'):
            name = arm+ext
            assert (raw.B/'direct-02/cells/train'/name).read_bytes().startswith((root/name).read_bytes())
    prompts = forensics.prompts(source/'input',train,table,True)
    ids = [r[0] for r in rows(source/'input')]
    assert ids==[i for i in range(cut,len(train)) if i!=6734]
    reader_rows = [dict(story=r['story'],questions=r['questions'][:1]) for r in train[cut:]]
    questions = forensics.tape(root/'questions',reader_rows)
    drafts = {}
    for pos,seq in rows(source/'drafts.jsonl'):
        assert ids[pos] not in drafts
        drafts[ids[pos]]=seq
    assert len(drafts)==prompts
    previous = raw.observations()
    repeats = 0
    for k,seq in drafts.items():
        if k in previous and seq:
            assert previous[k]==seq
            repeats+=1
    assert repeats==read(folder/'trained.json')['drafts']['repeated']
    assert sum(map(len,drafts.values()))==seal['counts']['decisions']
    streams = [raw.reader(root/('prior-'+k+'.bin')) for k in ('full','answer')]
    bank = Counter({literal_eval(k):v for k,v in rows(root/'prior.weights')})
    policy = lock['choices']['joint']
    skipped = []
    stats = Counter()
    for i,(row,l,r,scores,offer,credit) in enumerate(zip(train[cut:],*streams,field_rows(mem,'calibration'),
            rows(folder/'offers.jsonl'),rows(folder/'feedback.jsonl'),strict=True),cut):
        pair = [v if end else None for v,end in (l,r)]
        doc,q = raw.units(row['story']),raw.units(row['questions'][0])
        draft = raw.units(raw.decode(drafts[i],table)) if drafts.get(i) else None
        action,state,prior,proposal = observation(doc,q,draft,pair,scores,bank,policy)
        assert offer==[i,list(scores[0][1:3]),action,state]
        def reward(t):
            return raw.score(' '.join(t),row['answers']['input_text'][0])[0] if t else None
        assert credit==[i,state,reward(prior),reward(proposal)]
        if state is None:
            skipped.append(i)
        miss = [reward(t) for t in pair]==[0,0]
        stats['both_readers_missed']+=miss
        stats['both_missed_eligible']+=miss and state is not None
        stats['cycled']+=None in pair
    assert stats==read(folder/'trained.json')['coverage']
    seen,queries,initial,all_turns = set(),set(),set(),set()
    overlaps = Counter()
    for idx,row in enumerate(train):
        doc = raw.units(row['story'])
        q = raw.units(row['questions'][0])
        if idx<cut:
            seen.add(doc)
            queries.add(q)
            initial.add((doc,q))
            all_turns.update((doc,raw.units(v)) for v in row['questions'])
        else:
            overlaps.update(passage=int(doc in seen),question=int(q in queries),
                            pair=int((doc,q) in initial),pair_any_turn=int((doc,q) in all_turns))
    return dict(prompts=prompts,reader_rows=questions,native_repeats=repeats,skipped=skipped,
                incumbent_fit=prior_fit(train,root,lock,table,previous),
                prefix_repeats=overlaps,**stats)


def trajectory(seq,table,proposal,state,policy):
    """Hold the completed rival fixed. Change only direct prefix membership."""
    decoder = codecs.getincrementaldecoder('utf-8')()
    text = ''
    prev = changes = pending = 0
    votes = []
    for seen in (0,1):
        obs = [state[0],seen,*state[2:]]
        take = switches.choices(policy,obs)
        assert take==ledger.routes(policy,obs)
        votes.append(take[2])
    for token in seq:
        end,chunk = table[token]
        text+=decoder.decode(b'' if end else chunk,final=bool(end))
        pending+=bool(decoder.getstate()[0])
        words = raw.units(text)
        seen = int(bool(switches.occurs(words,proposal)))
        assert seen==raw.available(words,proposal)
        changes+=seen!=prev
        prev = seen
    assert prev==state[1] and text==raw.decode(seq,table)
    return Counter(decisions=len(seq),incomplete_utf8=pending,transitions=changes,
                   temporary_matches=int(changes>prev),final_seen=prev,
                   tentative_vote_changes=changes*(votes[0]!=votes[1]),
                   changed_from_empty=int(votes[0]!=votes[prev]))


def panel_data(name,source):
    if name=='coqa':
        data = raw.coqa('validation')
        for r,pair,entry in zip(data,raw.commitments(data,'free'),rows(forensics.QA/'raw'),strict=True):
            assert all(end for _,end in pair)
            yield (raw.units(r['story']),raw.units(r['questions'][0]),[v for v,_ in pair],
                   [x[0] for x in entry[2]['full']],[r['answers']['input_text'][0]])
    else:
        import pyarrow.parquet as pq
        path = raw.B/'lfm2-red-addone.parquet'
        assert sha(path)==read(source/'setup.json')['locks']['dataset']
        assert sha(source/'sealed.json')==read(ledger.RED/'external/design.json')['upstream']
        ledger.check(source,'sealed.json')
        streams = [raw.reader(source/(k+'.bin')) for k in ('full','answer')]
        for r,one,two,(_,seq) in zip(pq.read_table(path).to_pylist(),*streams,rows(source/'drafts.jsonl'),strict=True):
            assert one[1] and two[1]
            yield raw.units(r['context']),raw.units(r['question']),[one[0],two[0]],seq,r['answers']['text']


def confirm(name,source,mem,folder,table,bank,prior,policy):
    data = list(panel_data(name,source))
    exchanges = {row[0]:row for row in rows(folder/'exchange.jsonl')} if name=='external' else {}
    blind = struct.iter_unpack('<3IqIIq',(mem/(name+'-blind.trace')).read_bytes())
    movement = Counter()
    ids,previous = {},{}
    prefix_by_index = {}
    closed = []
    for i,record in exchanges.items():
        j = record[1]
        prefix_by_index[i] = data[min(i,j)][0]
        assert data[i][4]==data[j][4] and data[i][1]==data[j][1]
        if i<j and data[i][0][-1] in {'.','?','!'}:
            closed.append(i)
    for i,((doc,q,pair,seq,refs),arrays,test,action,grade) in enumerate(zip(data,field_rows(mem,name),
            blind,rows(folder/(name+'.jsonl')),rows(folder/(name+'.grades')),strict=True)):
        draft = raw.units(raw.decode(seq,table))
        old,state,inc,proposal = observation(doc,q,draft,pair,arrays,bank,prior)
        assert action==[i,list(arrays[0]),list(test[1:3]),old,state,ledger.routes(policy,state)]
        movement.update(trajectory(seq,table,proposal,state,policy))
        if i in exchanges:
            _,j,n,pre,signal,routes = exchanges[i]
            assert n==len(arrays[2])
            swapped = raw.units(raw.decode(data[j][3],table))
            alternate = observation(doc,q,swapped,pair,arrays,bank,prior)
            assert alternate[:2]==(pre,signal) and alternate[3]==proposal
            assert routes==ledger.routes(policy,signal)
        else:
            j=i
        short = prefix_by_index.get(i,doc)
        assert doc[:len(short)]==short
        literal = set(map(raw.units,refs))
        keys = ids.setdefault(min(i,j),{'':0})
        marks = []
        for candidate in (inc,proposal,doc[slice(*test[1:3])]):
            text = ' '.join(candidate)
            values = [raw.score(text,t) for t in refs]
            marks.append([keys.setdefault(raw.clean(text),len(keys)),max(v for v,_ in values),
                          values[0][0],int(candidate in literal),max(v for _,v in values),
                          int(raw.available(doc[len(short):],candidate) and not raw.available(short,candidate))])
        hits = [int(any(raw.available(t,r) for r in literal)) for t in (doc,draft)]
        phrase = draft[slice(*old[1])] if old[1] else None
        seen = any(raw.clean(' '.join(draft[a:b])) in set(map(raw.clean,refs))
                   for a in range(len(draft)) for b in range(a+1,len(draft)+1))
        previous[i]=inc
        flags = [*hits,int(pair[0]==pair[1]==phrase),int(seen),
                 int(raw.available(draft,previous[j])) if j<i else None]
        assert grade==[i,ranking(doc,refs,*arrays[1:]),marks,flags],(name,i,grade,marks,flags)
    return dict(rows=len(data),exchanges=len(exchanges),growing=movement,closed=closed)


def review(mem,prior,drafts,folder,replay,out):
    ledger.verify(folder)
    trace = read(replay)
    assert trace['reader']==sha(mem/'sealed.json')==sha(folder/'mem.json')
    assert trace['program']==sha(HERE/'replay_mem.py')
    table = raw.native()
    checks = dict(calibration=prefix(prior,drafts,mem,folder,table))
    weights = Counter({literal_eval(k):v for k,v in rows(raw.B/'lfm2-interval-01/intact.switch')})
    pref = read(raw.CHOICE/'observed.json')['choices']['joint']
    policy = read(folder/'trained.json')['policy']
    for name in ('coqa','external'):
        checks[name] = confirm(name,raw.B/'lfm2-red-01',mem,folder,table,weights,pref,policy)
    pairs = [(i,j) for i,j,*_ in ledger.original('external')[2]]
    changes = list(extension.positions(mem,pairs))
    checks['extension'] = extension.compare(folder,changes)
    assert all(not n for i,j,n,_ in changes if i in checks['external']['closed'])
    raw.save(out,dict(results=sha(folder/'results.json'),replay=trace,checks=checks,
             code={k:sha(HERE/k) for k in ('DIAGNOSTICS.md','capacity.py','audit_rails.py',
                                            'extension.py','../redteam/forensics.py')},changes=changes,
             limit=capacity.bound(folder)))
    print('Replay',sha(out),'capacity',read(out)['limit'])


if __name__=='__main__':
    assert __debug__
    review(*map(Path,sys.argv[1:]))
