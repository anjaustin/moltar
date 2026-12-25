"""Hindsight limits only. Exhaust the 16-address family without selecting a policy."""
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recount as ledger


def outcome(panel,folder,thresholds):
    actions = ledger.rows(folder/(panel+'.jsonl'))
    grades = ledger.rows(folder/(panel+'.grades'))
    return [(ledger.key(obs,thresholds),marks[0][1],marks[1][1])
            for (_,_,_,_,obs,_),(_,_,marks,_) in zip(actions,grades,strict=True)]


def bound(folder):
    report = ledger.check(folder,'results.json')['report']
    policy = ledger.read(folder/'trained.json')['policy']
    data = outcome('external',folder,policy['thresholds'])
    coqa = outcome('coqa',folder,policy['thresholds'])
    _,old,mixed,_ = ledger.original('external')
    pairs = [(i,j) for i,j,*_ in mixed]
    # One bit per question pair. For each input, a switch changes
    # correctness exactly where its two proposals differ in correctness.
    left,right,blocked = 0,0,0
    flip = [[0,0] for _ in range(16)]
    all_rows = [0]*16
    coqa_diff = [0]*16
    coqa_cost = [0]*16
    for addr,before,after in coqa:
        coqa_diff[addr]+=after-before
        coqa_cost[addr]+=before and not after
    for addr,before,after in data:
        all_rows[addr]+=before and not after
    for k,(i,j) in enumerate(pairs):
        left|=data[i][1]<<k
        right|=data[j][1]<<k
        for side,row in enumerate((i,j)):
            addr,before,after = data[row]
            if before!=after:
                flip[addr][side]|=1<<k
        if data[i][1] and not data[j][1] and not (old[j][2] or old[j][3][0][1] or old[j][3][1][1]):
            blocked|=1<<k
    prior = left&right
    assert prior.bit_count()==189 and blocked.bit_count()==64
    def evaluate(l,r):
        both = l&r
        return both.bit_count(),(prior&~both).bit_count(),(blocked&both).bit_count()

    # Gray order toggles exactly one address at a time.
    l,r = left,right
    counts = Counter()
    total,closs,eloss = 189,0,0
    max_clean = max_kept = max_all = max_blocked = max_no_harm = 0
    costs = Counter()
    for step in range(1<<16):
        mask = step^(step>>1)
        if step:
            idx = (step&-step).bit_length()-1
            l^=flip[idx][0]
            r^=flip[idx][1]
            sign = 1 if mask>>idx&1 else -1
            total+=sign*coqa_diff[idx]
            closs+=sign*coqa_cost[idx]
            eloss+=sign*all_rows[idx]
        score,lost,restored = evaluate(l,r)
        counts['tables']+=1
        counts['strict']+=bool(restored and not lost)
        counts['preserve']+=not lost
        max_all=max(max_all,score)
        max_blocked=max(max_blocked,restored)
        if restored:
            costs[lost]+=1
        if not lost:
            max_kept=max(max_kept,score)
            max_clean=max(max_clean,restored)
        if not closs and not eloss:
            assert not lost
            max_no_harm=max(max_no_harm,score)
        if mask==policy['policy']&65535:
            result = report['external']['both']['learned']
            assert (score,lost,restored)==(result['both'],result['lost'],result['from_blocked'])
            assert total==report['coqa']['panels']['coqa']['scores']['learned']['exact']
            assert closs==report['coqa']['panels']['coqa']['scores']['learned']['lost']
            assert eloss==report['external']['panels']['external']['scores']['learned']['lost']

    # Any recovery of a blocked pair requires switching the extended
    # address. Turning every other switch off preserves its originally
    # correct side and cannot cost any additional prior paired successes.
    # If both sides have this address and MEM breaks the original, the
    # pair is impossible to recover within this family.
    can_recover = 0
    prices = []
    costs_by_address = []
    for addr,(u,v) in enumerate(flip):
        after = (left^u)&(right^v)
        cost = (prior&(u|v)).bit_count()
        restored = (after&blocked).bit_count()
        costs_by_address.append([addr,restored,cost])
        if after&blocked:
            can_recover|=after&blocked
            prices.append(cost)
    assert min(prices,default=None)==min(costs,default=None)
    assert bool(counts['strict'])==(0 in prices)
    return dict(**counts,max_both=max_all,max_restored=max_blocked,max_preserving=max_kept,
                max_restored_preserving=max_clean,max_without_any_row_loss=max_no_harm,
                min_loss_for_one=min(prices,default=None),individually_possible=can_recover.bit_count(),
                single_address=costs_by_address)


if __name__=='__main__':
    assert __debug__
    print(bound(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'record'))
