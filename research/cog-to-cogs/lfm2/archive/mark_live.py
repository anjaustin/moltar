"""Apply individually reviewed whole-answer grades to sealed live observations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check_live as c

MARKS={
    # The schedule establishes that M departs at 16:57. No evidence says
    # that M leaves another bus. The relationship asserted is unsupported.
    'd2aac83c0f56ae4da79655485e54a6c8eef0a5c9ac5b493e2a73756189da0264':'C',
}

def apply(p):
    ledger,sheet=c.review(p)
    assert sheet==c.get(p/'review.json') and sheet and set(sheet)<=MARKS.keys()
    grades={k:dict(item,mark=MARKS[k])for k,item in sheet.items()}
    c.save(p/'judgments.json',dict(review=c.sha(p/'review.json'),marks=grades,code=c.sha(__file__)))
    for row in ledger:
        if isinstance(row['after'],str):row['after']=grades[row['after']]['mark']=='S'
    c.score(p,ledger)
    c.save(p/'graded.lock',{k:c.sha(p/k)for k in ('judgments.json','results.json','review.json','graded.json')})

if __name__=='__main__':
    assert __debug__
    apply(Path(sys.argv[1]).resolve())
