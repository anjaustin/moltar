"""Separate judgments for the exact 277 study 19 review records.

Apply the original support rubric to the whole answer. A short answer
identifying the bus and its single time is unambiguous in this context.
The repeated 'at' is a disfluency, not a second assertion. Record such
answers separately, including fragments and awkward word order. Keep
the original strict grammar of the other panels untouched.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check as c

def apply():
    p=c.P
    h=c.sha(p/'review.json')
    assert h=='079ebba173747f967818c220237374818cfb88c936d238839de27da7062c6d32'
    output,sheet=c.verify()
    assert sheet==c.get(p/'review.json') and len(sheet)==277
    prior=c.get(c.HERE/'follow/judgments.json')['marks']
    labels={}
    forms={}
    for key,row in sorted(sheet.items()):
        assert c.design.digest(row)==key
        q,a=row['question'],row['answer']
        times,dest=c.design.solve(row['passages'])
        if a.startswith('Bus '):
            bus=a[4]
            assert q==f'What time does bus {bus} leave?'
            (clock,)=c.re.findall(r'\d\d:\d\d',a)
            variants={f'Bus {bus} at {clock}.':'fragment',f'Bus {bus} at {clock}':'fragment',
                      f'Bus {bus} at {clock} leaves.':'postposed verb',
                      f'Bus {bus} leaves at at {clock}.':'doubled at'}
            forms[key]=variants[a]
            label='S' if clock==times[bus]else 'C'
            assert (label=='C')==key.startswith('e7cff')
        elif q.startswith('What time'):
            bus=q.split()[-2]
            other='M'if bus=='K'else 'K'
            first,second,conclusion=c.re.findall(r'\d\d:\d\d',a)
            assert (times[bus],times[other])==(first,second)
            if key.startswith('da67e7f'):
                assert prior[key]['mark']=='S' and conclusion==first
                label='S'
            else:
                # Wrong final bus/time assignment or a new invented minute.
                assert conclusion!=first
                label='C'
        else:
            assert q=='What is the destination of bus M?' and dest['M']=='Moss'
            if 'heads to Moss.' in a:
                # Both clocks and the subsequent route statement agree.
                assert a.startswith('M leaves at ') and c.re.findall(r'\d\d:\d\d',a)==[times['M'],times['K']]
                assert a.split('heads to Moss.')[1]in ('',' Therefore, the destination of bus M is Moss.')
                label='S'
            else:
                # 'leaves Moss' invents a departure point. Other replies
                # conclude Knoll or claim simultaneous departures.
                assert 'M leaves Moss' in a or 'destination is Knoll' in a
                label='C'
        labels[key]=dict(row,mark=label)
        if key in prior:assert labels[key]==prior[key]
    c.save(p/'judgments.json',dict(code=c.sha(__file__),sheet=h,marks=labels,nonstandard=forms))
    for x,items in output.values():
        for r in items.values():
            if r['grade'] is None:r['grade']=labels[r['review']]['mark']
    c.score(output)
    c.save(p/'graded.lock',{k:c.sha(p/k)for k in ('judgments.json','results.json','review.json','graded.json')})

if __name__=='__main__':
    assert __debug__
    apply()
