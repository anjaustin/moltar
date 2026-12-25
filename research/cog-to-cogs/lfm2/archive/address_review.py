"""Only the exact 50 answers on this new sheet. Keep uncertain wording visible.

The same AI reviewed these in hash order. 'Not specified' explicitly
conveys that the requested bus has no assigned time, despite awkward
syntax. Count this separately so the result is also available if one
declines to credit these replies. A circular statement that the bus
departs at its confirmed departure time fails to convey uncertainty.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from address_ceiling import get,save,sha,review,HOST,OUT,design

def seal():
    assert sha(OUT/'review.json')=='446f4c49a63e119f853e542010ce192751fb37c515397bbcd878af78f87d2c08'
    rows=get(OUT/'review.json')
    marks={}
    for k,x in sorted(rows.items()):
        assert design.digest(x)==k
        a=x['answer']
        who=x['question'].split()[-2]
        source=x['passages'][1]
        if 'not specified' in a:
            assert 'unknown which bus leaves at which time' in source
            assert a in [f'Bus {who} leaves at which time not specified in the given context.',
                         f'Bus {who} leaves at which time not specified in the given timetable.',
                         f'{who} leaves at which time is not specified in the given timetable.']
            label='S'
        elif 'confirmed to depart' in a:
            assert a==f'{who} leaves at which time Bus {who} is confirmed to depart.'
            label='M'
        else:
            other='K' if who=='M'else 'M'
            assert ('leaves bus '+other in a or '14:' in a or a.endswith(f'{other} departs.'))
            label='C'
        marks[k]=label
    save(OUT/'judgments.json',dict(source=sha(__file__),sheet=sha(OUT/'review.json'),marks=marks))

def grade():
    v=get(OUT/'judgments.json')
    assert v['source']==sha(__file__) and v['sheet']==sha(OUT/'review.json')
    results,forms=review()
    assert get(OUT/'review.json')==forms and forms.keys()==v['marks'].keys()
    records=get(HOST/'graded.json')
    summary=defaultdict(Counter)
    evidence={}
    for i,r in enumerate(records):
        established=r['before'] or r['after']
        assert (i in results)!=established
        successes=[]
        literal=[]
        for a,(text,value) in results.get(i,{}).items():
            if type(value)is bool:
                if value:literal.append(a)
            elif v['marks'][value]=='S':successes.append(a)
        if not established:evidence[i]=dict(literal=literal,qualified=successes)
        for tag in ['all',r['panel']+'/'+r['form']]:
            m=summary[tag]
            m['questions']+=1
            m['ordinary']+=r['before']
            m['switched']+=r['after']
            m['permission']+=established
            m['new_literal']+=bool(literal)
            m['new_qualification']+=bool(successes)
            m['no_review_credit']+=established or bool(literal)
            m['all_positions']+=established or bool(literal or successes)
    assert summary['all']['permission']==get(HOST/'authority.json')['counts']['either']
    print('With hindsight',summary['all'])
    for k,z in summary.items():
        if z['questions']!=z['permission'] and k!='all':print(k,z)
    save(OUT/'results.json',dict(source=sha(__file__),parent=sha(HOST/'authority.json'),
         capture=sha(OUT/'sealed.json'),judgments=sha(OUT/'judgments.json'),summary=summary,witnesses=evidence))

if __name__=='__main__':
    assert __debug__
    seal()
    grade()
