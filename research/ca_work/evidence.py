"""Retrospective measurements from the archived Moto bytes. No new submissions."""

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ca_routing"))
import paired_audit as aie
import physical_audit as gpu


def compare(delta):
    return "saved" if delta > 0 else "extra" if delta < 0 else "equal"


def parity():
    """One intact and one interrupted-write lane per target and training pair."""
    gpu.archive()
    baseline = gpu.parity()
    lanes = gpu.traces("parity/gpu.xz")
    taps = sum(4 << (5*j) for j in range(4))
    totals, windows, query, matched, sweeps = (Counter() for _ in range(5))
    for i, (h, a, b) in enumerate(product(range(4), range(16), range(16))):
        intact, cut = lanes[i], lanes[i+1024]
        candidates = [g for g in range(4) if all(gpu.truth(h, x) == gpu.truth(g, x) for x in (a, b))]
        old_cost = []
        for name, lane in (("intact", intact), ("cut", cut)):
            prior = 0
            for t in range(276):
                active, bits, _ = lane[3*t:3*t+3]
                gpu.check(bits ^ prior == active, "visit/XOR disagreement")
                prior = bits
                totals[name+"_all"] += gpu.ones(active)
            old_cost.append(sum(gpu.ones(u) for u in lane[:3*276:3]))
        totals["whole_"+compare(old_cost[1]-old_cost[0])] += 1
        uses = 0
        for x in range(16):
            t = 52+14*x
            costs = []
            for name, lane in (("intact", intact), ("cut", cut)):
                cost = sum(gpu.ones(u) for u in lane[3*t:3*(t+14):3])
                totals[name+"_window"] += cost
                costs.append(cost)
                gpu.check(lane[3*(t+14)-1] == 0, "question failed to drain")
            # The last write at 50 reaches W at 51, then terminal V at 52.
            # No V tap is wired on that first tick. Discharge is still paid for.
            tail = intact[3*t-1]
            gpu.check(tail == intact[3*t] & taps and not cut[3*t-1], "unidentified carry-in")
            if tail:
                gpu.check(not x and tail == (intact[3*50] & (taps >> 2)) << 2, "wrong spill source")
                totals["affected_lanes"] += 1
            totals["teaching_tail"] += gpu.ones(tail)
            delta = costs[1]-costs[0]
            windows[compare(delta)] += 1
            actual = delta+gpu.ones(tail)
            query[compare(actual)] += 1
            uses += costs[0]-gpu.ones(tail)
            pos = 3*(t+13)
            opinions = {gpu.truth(g, x) for g in candidates}
            if x not in (a, b) and len(opinions) == 1:
                gpu.check(intact[pos] >> 31 == gpu.truth(h, x), "wrong determined answer")
                if intact[pos] >> 31 == cut[pos] >> 31:
                    matched[compare(actual)] += 1
                else:
                    totals["cut_wrong"] += 1
        sweeps[f"{len(candidates)} candidates, {uses} visits"] += 1
    gpu.check(totals["cut_wrong"] == baseline["cut_forced_errors"] and
              sum(matched.values())+totals["cut_wrong"] == baseline["forced"], "matched cohort")
    return {"totals": totals, "raw": windows, "query_only": query, "same_correct_unseen": matched, "sweeps": sweeps}


def tiles():
    aie.archive()
    trace, stats = aie.measure()
    aie.score(trace)
    buckets = Counter()
    increases = []
    for row, col in product(range(8), range(4)):
        results = []
        for x in (col, col+4):
            k = aie.offset(x, row)
            costs = []
            for t in range(10):
                bits, active = trace[t]
                gpu.check(bits ^ trace[t+1][0] == active, "AIE visit/XOR")
                costs.append(aie.count((active >> k) & aie.TILE))
            results.append((sum(costs), (trace[9][1] >> (k+8*120+8)) & 1))
        (learned, a), (diverted, b) = results
        buckets[str(learned-diverted)] += 1
        if learned > diverted:
                increases.append({"teacher": row % 4, "label": row//4, "question": col,
                                  "intact": learned, "diverted": diverted, "outputs": [a, b]})
    return {"visits": [aie.count(p) for _, p in trace[:10]], "pair_deltas": buckets,
            "increases": increases, "logical_updates": stats["updates"], "bytes_per_frame": 1717200}


if __name__ == "__main__":
    print(json.dumps({"PowerVR": parity(), "AIE": tiles()}, indent=2, sort_keys=True))
