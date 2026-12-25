"""Public checks using stored numeric outcomes and the standard library."""
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import arbitration as g
import capacity
import extension
import recount as ledger
from audit_rails import ranking,raw


def circuits():
    simulator = raw.ROOT/'archive/research/ca_routing'
    assert raw.sha(simulator/'learn.py')=='b9b422c3e7db37986e451dd72556a337371e6594790cee2cb24bcf747375122d'
    assert raw.sha(simulator/'fabric.py')=='de005562fbe6e40272aa65bd3d46c7e06673c3faeb31cc5bbfecdc898d116887'
    checks = 0
    for net,inputs in [
        (g.route,product((0,1),repeat=6)), (g.mask,product((0,1),repeat=2)),
        (g.learn,[(1,1,x,1-x,*g.bits(3,11),*g.bits(31,11)) for x in (0,1)]),
        (g.freeze,[(*g.bits(x,11),*g.bits(y,11)) for x,y in ((0,1),(1,0),(1,1))]),
        (g.address,[(0,0,1,*g.bits(3,64),*g.bits(2,64),*g.bits(1,64),*g.bits(10,64))]),
        (g.subtract,[(*g.bits(8,64),*g.bits(g.unsigned(-2),64))]),
        (g.compare,[(*g.bits(2,64),*g.bits(1,64))])]:
        for values in inputs:
            assert net().literal(values)==net().run(values)
            checks+=1
    sorts = 0
    for n in range(1,9):
        for arr in product((0,1),repeat=n):
            assert g.order(arr)==sorted(arr)
            sorts+=1
    for x,y in product((-101,-1,0,32,1<<35),repeat=2):
        if x>=y:
            assert g.gap(x,y)==x-y
    print('Literal switch runs:',checks,'binary sort patterns:',sorts)


def ranks():
    checks = 0
    for n in range(1,6):
        for doc in product(('top','-','ai','the'),repeat=n):
            offsets = [i*n-i*(i-1)//2 for i in range(n)]
            field = [(i*7)%5 for i in range(n*(n+1)//2)]
            entries = [(field[offsets[a]+b-a-1],raw.clean(' '.join(doc[a:b])))
                       for a in range(n) for b in range(a+1,n+1)]
            entries.sort(key=lambda r:-r[0])
            for refs in ([''],['top'],['ai top','ai ai'],['top top ai']):
                expected = next((k for k,(_,text) in enumerate(entries,1) if text in refs),0)
                assert ranking(doc,refs,offsets,field)==expected
                checks+=1
    print('Rank and tie checks:',checks)


def main(folder,audit):
    if folder.resolve()==HERE/'record':
        assert ledger.sha(audit)=='3b9444b1add37aa5084d78d90cc2b8cd78d88d23262d326c018155b64dda8655'
        assert ledger.sha(folder/'results.json')=='df78f9705b08ab6874e35d2bd43572dfb9a35a2b3475a2b05f329281cdccd83e'
    for path in HERE.glob('*.py'):
        compile(path.read_bytes(),path.name,'exec')
    ledger.verify(folder)
    info = ledger.read(audit)
    assert info['results']==ledger.sha(folder/'results.json')
    assert all(ledger.sha(HERE/k)==h for k,h in info['code'].items())
    proof = info['replay']
    assert proof['program']==ledger.sha(HERE/'replay_mem.py')
    assert proof['helper']==ledger.sha(ledger.RED/'independent.py')
    assert proof['reader']==ledger.sha(folder/'mem.json')
    assert proof['sizes']==ledger.read(folder/'mem.json')['sizes']
    mem = ledger.read(folder/'mem_training.json')
    assert all(proof['training'][k]==v for k,v in mem['training'].items())
    assert (proof['training']['addresses'],proof['training']['nonzero'])==(mem['cells'],mem['nonzero'])
    trained = ledger.read(folder/'trained.json')
    verification = info['checks']['calibration']
    assert all(verification[k]==v for k,v in trained['coverage'].items())
    feedback = ledger.rows(folder/'feedback.jsonl')
    assert [i for i,s,*_ in feedback if s is None]==verification['skipped']
    assert trained['policy']==g.fit(feedback)
    for panel in ('coqa','external','exchange'):
        items = ledger.rows(folder/(panel+'.jsonl'))
        for item in items:
            assert g.choices(trained['policy'],item[-2])==item[-1]
        if panel!='exchange':
            replay = info['checks'][panel]
            assert replay['rows']==len(items) and replay['growing']['final_seen']==sum(x[-2][1] for x in items)
        else:
            assert info['checks']['external']['exchanges']==len(items)
    circuits()
    ranks()
    assert info['limit']==capacity.bound(folder)
    assert info['checks']['extension']==extension.compare(folder,info['changes'])
    closed = set(info['checks']['external']['closed'])
    assert closed<={i for i,j,n,_ in info['changes'] if not n}
    _,_,mixed,_ = ledger.original('external')
    actions = ledger.rows(folder/'external.jsonl')
    marks = ledger.rows(folder/'external.grades')
    only_added = [marks[j][2][actions[j][-1][2]] for _,j,*_ in mixed]
    assert not any(out[1] and out[5] for out in only_added)
    print('Hindsight capacity:',{k:v for k,v in info['limit'].items() if k!='single_address'})


if __name__=='__main__':
    if not __debug__ or sys.version_info<(3,10):
        sys.exit('Use Python 3.10+ with assertions enabled.')
    if len(sys.argv)>1:
        main(*map(Path,sys.argv[1:]))
    else:
        main(HERE/'record',HERE/'audit.json')
