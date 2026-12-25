"""Apply the review of the 23 distinct question/response forms to the sealed sheet."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import HERE, read, get, sha, save, design

path=HERE/'branch'
assert sha(path/'review.json')=='8d24e711ac5c3795e2fb265236d7db327495a35c0f66e003c3d78b26bd2780fd'
_,_,items,_=read()
sheet=get(path/'review.json')
assert items==sheet
assert len({(r['question'],r['answer']) for r in sheet.values()})==23
for k,r in sorted(sheet.items()):
    answer=r['answer']
    assert k==design.digest(r)
    times,destinations=design.solve(r['passages'])
    assert set(destinations.values())=={'Knoll','Moss'} and set(times)=={'K','M'}
    if r['question'].startswith('What time'):
        assert all(t[:2] in ('09','11')for t in times.values())
        if answer in ('Bus M leaves at a specific time.', 'Bus M leaves at a specified time.'):
            r['mark']='M' # No clock.
        else:
            # Unsupported 8 o'clock, leaving a destination, or an assertion
            # that someone leaves a bus. The sources say the bus departs.
            assert re.fullmatch(r'Bus [KM] leaves at 8:00 [AP]M\.|Bus K leaves Moss at some time\.|'
                                r'(?:M leaves bus|K leaves bus M) at (?:09|11):\d\d\.',answer)
            r['mark']='C'
    else:
        assert r['question'].startswith('What is the destination')
        if answer.endswith('is the specified location.'):
            r['mark']='M' # The requested name is missing.
        else:
            # Invented places or a claim that the two distinct destinations coincide.
            assert answer.endswith(('is City Center.','is City Hall.','is the city center.',
                                    'is the destination of bus M.'))
            r['mark']='C'
save(path/'grades.json',sheet)
save(path/'grades.lock',{p.name:sha(p)for p in [path/'review.json',path/'grades.json',path/'sealed.json',Path(__file__),HERE/'judge.py']})
print('Judgments bound to original questions and evidence:',len(sheet),sha(path/'grades.lock'))
