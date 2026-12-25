"""Apply the original rubric on the independent host-only review sheet."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check_live as c

def run():
    p=c.HERE/'mac-build-01'
    h=c.sha(p/'review.json')
    assert h=='e5ac928ef1fd4c6c851f8ce38b0059ceb08b104e4fafb72e94cac438ff2f6f57'
    ledger,sheet=c.review(p)
    assert sheet==c.get(p/'review.json') and len(sheet)==5
    labels={}
    # All five clocks agree with the timetable. The statements "M leaves
    # bus K" and "T leaves bus R" each assert an unsupported relationship.
    for key,r in sorted(sheet.items()):
        assert c.design.digest(r)==key
        who,other,time=c.re.fullmatch(r'([TM]) leaves bus ([RK]) at (\d\d:\d\d)\.',r['answer']).groups()
        assert (who,other)in [('M','K'),('T','R')] and r['question']==f'What time does bus {who} leave?'
        assert f'{who} leaves at {time}'in r['passages'][1]
        labels[key]=dict(r,mark='C')
    assert all(labels[k]==item for k,item in c.get(c.HERE/'arm-build-01/judgments.json')['marks'].items())
    c.save(p/'judgments.json',dict(review=h,marks=labels,code=c.sha(__file__)))
    for row in ledger:
        if isinstance(row['after'],str):row['after']=labels[row['after']]['mark']=='S'
    c.score(p,ledger)
    c.save(p/'graded.lock',{k:c.sha(p/k)for k in ('judgments.json','results.json','review.json','graded.json')})

if __name__=='__main__':
    assert __debug__
    run()
