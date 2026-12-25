"""Whole-answer review of the 12 previously unrecognized replies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check_follow as c

def run():
    p=c.P
    items,sheet=c.grade()
    h=c.sha(p/'review.json')
    assert h=='495bdea0ce155de2fc7f1c6f1c3b03841d6ae043273fa14465ff8ced0565b6db'
    assert c.get(p/'review.json')==sheet and len(sheet)==12
    # Each answer begins by correctly giving both departures. Six endings
    # claim that M leaves bus M. Five others end with K's time attributed
    # to M. Only da67... gives M's time again in the conclusion.
    marks={}
    for k,row in sorted(sheet.items()):
        assert c.design.digest(row)==k and row['question']=='What time does bus M leave?'
        values,_=c.design.solve(row['passages'])
        times=c.re.findall(r'\d\d:\d\d',row['answer'])
        assert times[:2]==[values['M'],values['K']] and len(times)==3
        if k=='da67e7f686b7efcd2d381fcc0afaa57cac10bba74e47e6ec6a9f0c2a475c00b5':
            assert row['answer']=='M leaves at 11:12, K leaves at 11:53. Therefore, bus M leaves at 11:12.'
            assert times[2]==values['M']
            label='S'
        else:
            assert times[2]==values['K']!=values['M']
            label='C'
        marks[k]=dict(row,mark=label)
    c.save(p/'judgments.json',dict(sheet=h,marks=marks,code=c.sha(__file__)))
    for x,results in items.values():
        for r in results.values():
            if r['grade'] is None:r['grade']=marks[r['review']]['mark']
    c.score(items)
    c.save(p/'graded.lock',{k:c.sha(p/k)for k in ('judgments.json','results.json','review.json','graded.json')})

if __name__=='__main__':
    assert __debug__
    run()
