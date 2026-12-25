"""Post-hoc passage extension analysis. The model never sees a boundary."""
from collections import Counter
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recount as ledger


def positions(mem,pairs):
    trace = list(struct.iter_unpack('<3IqIIq',(mem/'external.trace').read_bytes()))
    base = [0]
    for n,*_ in trace:
        base.append(base[-1]+4*n*(n+1))
    with (mem/'external.field').open('rb') as f:
        def scores(i):
            f.seek(base[i])
            return memoryview(f.read(base[i+1]-base[i])).cast('q')
        for i,j in pairs:
            original,extended = scores(i),scores(j)
            n,a,b,peak,*_ = trace[i]
            m,x,y,high,*_ = trace[j]
            assert n<m
            src = dest = changed = 0
            for k in range(n):
                w = n-k
                before,after = original[src:src+w],extended[dest:dest+w]
                if before!=after:
                    changed+=sum(u!=v for u,v in zip(before,after,strict=True))
                src+=w
                dest+=m-k
            old_peak_now = extended[m*a-a*(a-1)//2+b-a-1]
            assert old_peak_now<=high
            if not changed:
                assert old_peak_now==peak and (y>n or (x,y)==(a,b))
            yield [i,j,changed,old_peak_now]


def compare(record,changes):
    actions = ledger.rows(record/'external.jsonl')
    grades = ledger.rows(record/'external.grades')
    _,archive,mixed,_ = ledger.original('external')
    stats = {k:Counter() for k in ('paired','lost','blocked')}
    for (p,q,num,now),(i,j,old,_) in zip(changes,mixed,strict=True):
        assert (p,q)==(i,j)
        n,a,b,peak,*_ = actions[i][1]
        m,x,y,high,*_ = actions[j][1]
        total = n*(n+1)//2
        assert n<m and 0<=num<=total and now<=high
        if not num:
            assert now==peak and (y>n or (x,y)==(a,b))
        lost = old[0][1] and not old[7][1]
        blocked = lost and not (archive[j][2] or archive[j][3][0][1] or archive[j][3][1][1])
        before,after = grades[i][2][1][1],grades[j][2][1][1]
        for label,subset in [('paired',True),('lost',lost),('blocked',blocked)]:
            if not subset:
                continue
            counts = stats[label]
            counts.update(pairs=1,original_spans=total,changed_scores=num,
                          unchanged_fields=int(not num),same_position=int((a,b)==(x,y)),
                          different_original=int(y<=n and (a,b)!=(x,y)),
                          crossing=int(x<n<y),addition=int(x>=n),
                          changed_peak_score=int(peak!=now),mem_before=before,mem_after=after,
                          mem_both=before&after,mem_lost_to_addition=int(before and not after and x>=n),
                          correct_passed_by_new=int(before and not after and not num))
    return stats


if __name__=='__main__':
    assert __debug__
    mem,record = map(Path,sys.argv[1:])
    pairs = [(i,j) for i,j,*_ in ledger.original('external')[2]]
    print(compare(record,positions(mem,pairs)))
