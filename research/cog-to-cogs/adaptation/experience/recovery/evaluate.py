"""Offline P1 evaluation. The runtime gets only one request and its own measurements."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panels as d
from panels import e, p0, r

RECORDS = d.HERE/"records"
JOBS = ("signals", "probes", "audit")


def ledger(folder):
    return "".join(f"{p0.d.sha(folder/(job+'.jsonl'))}  {job}.jsonl\n" for job in JOBS)


def probe_votes(raw):
    if set(raw) != r.FORMS:
        raise ValueError("probe vocabulary mismatch")
    return {pattern:r.check_probes(pattern, examples) for pattern, examples in raw.items()}


def load(folder=RECORDS):
    lock = d.locked()
    if ledger(folder) != (folder/"records.sha256").read_text():
        raise ValueError("changed recovery observations")
    rows, guards = d.cases()
    def read(job):
        with (folder/(job+".jsonl")).open() as stream:
            header = json.loads(next(stream))
            assert header["job"] == job and header["freeze"] == lock and header["base"] == e.BASE
            assert header["seconds"] > 0 and header["device"] == "mps"
            return [json.loads(line) for line in stream]
    def indexed(data, audit):
        assert [v["index"] for v in data] == [i for i,row in enumerate(rows)
                                               if not audit or row["block"] < 2]
        return {x["index"]:x for x in data}
    probes, = read("probes")
    audit_probes, *audit = read("audit")
    return rows, guards, indexed(read("signals"), False), probes, indexed(audit, True), audit_probes


def run(case, record, probes, memory):
    raw, swapped = record["original"], record["swapped"]
    trace = e.observe(case, raw)
    before = r.local(case, raw["scores"][1])
    gap = r.paired(case, before, swapped)
    slot = r.position(gap)
    winner = None if slot is None else case.clocks[slot]
    counts = r.support(case, probes[r.form(case)])
    proposal = case.clocks[counts.index(max(counts))] if max(counts) >= e.SUPPORT else None
    def twin(synthetic):
        assert synthetic == r.exchanged(case)
        return swapped
    outcome = r.decide(memory, case.route, case.body, lambda _: raw, twin, probes)
    base = outcome.previous.time
    full, focused = [case.clocks[i] if i is not None else None for i in (trace.full, trace.focus)]
    first, second = r.margin(case, before), r.margin(r.exchanged(case), swapped)
    eligible = outcome.previous.reason in ("insufficient experience", "actions disagree")
    answers = dict(original=base if r.form(case) in e.UPDATES else None, baseline=base,
                   full=full, focused=focused, fill=focused if eligible else base,
                   flip=focused if first*second > 0 else None,
                   exchange=winner, probes=proposal, confirmed=winner if winner == proposal else None,
                   ungated=winner if eligible else base, recovered=outcome.decision.time)
    return answers, outcome


def audit(rows, records, primary, checks, repeated, memory):
    deltas = []
    def compare(left, right):
        assert set(left) == set(right)
        for key in left:
            assert len(left[key]) == len(right[key]) == 4
            deltas.extend(abs(x-y) for x,y in zip(left[key], right[key]))
    a, b = probe_votes(primary), probe_votes(repeated)
    for pattern in r.FORMS:
        for x,y in zip(primary[pattern], repeated[pattern]):
            for u,v in zip(x,y):
                compare(u["scores"], v["scores"])
    counts = Counter()
    for i, second in checks.items():
        first = records[i]
        x, y = first["original"], second["original"]
        for u,v in zip(x["scores"], y["scores"]):
            compare(u, v)
        compare(first["swapped"]["scores"], second["swapped"]["scores"])
        case = d.parse(rows[i])
        counts["state"] += x["state"] != y["state"]
        counts["preferences"] += e.observe(case, x).actions() != e.observe(case, y).actions()
        counts["decisions"] += run(case, first, a, memory)[0] != run(case, second, b, memory)[0]
    counts["probes"] = sum(a[k] != b[k] for k in a)
    assert len(checks) == 144 and len(deltas) == 6720
    return dict(counts, tokens=len(deltas), max_delta=max(deltas), deviations=sum(x > 1e-4 for x in deltas),
                passed=max(deltas) <= 1e-4 and not any(counts.values()))


def interval(vector):
    rng = Random(611354)
    draws = sorted(sum(sum(rng.choices(vector[j::4], k=d.N//4)) for j in range(4))
                   for _ in range(10000))
    return [round(100*x/(8*d.N), 2) for x in (sum(vector), draws[249], draws[9749])]


def status(pred, expected):
    return "withheld" if pred is None else "right" if pred == expected else "wrong"


def summarize(items):
    assert len(items) == d.N*24
    stats, by_family, swaps = {}, {}, {}
    for method in items[0][1]:
        counts = Counter()
        sub = [Counter() for _ in range(4)]
        hit = {}
        for row, choices, _ in items:
            mark = status(choices[method], row["gold"])
            counts[mark] += 1
            sub[row["family"]][mark] += 1
            hit[row["block"],row["family"],row["role"],row["variant"]] = mark == "right"
        vector = []
        for block in range(d.N):
            changed = 0
            for family in range(4):
                counts["direction"] += all(hit[block,family,role,"base"] for role in (0,1))
                for role in (0,1):
                    original = hit[block,family,role,"base"]
                    changed += original and hit[block,family,role,"swap"]
                    counts["stable"] += original and hit[block,family,role,"stable"]
            vector.append(changed)
        counts["swap"] = sum(vector)
        stats[method], by_family[method], swaps[method] = counts, sub, vector
    changes = {}
    for method in ("baseline", "focused", "fill", "ungated"):
        changes[method] = Counter(status(choices[method], row["gold"])+" -> "+
                                  status(choices["recovered"], row["gold"])
                                  for row, choices, _ in items)
    vs = {k:interval([x-y for x,y in zip(swaps["recovered"], swaps[k])])
          for k in ("baseline", "focused")}
    main = stats["recovered"]
    passed = (not main["wrong"] and main["right"] >= .95*len(items) and
              all(s["right"] >= .80*len(items)/4 for s in by_family["recovered"]) and
              min(main["swap"], main["stable"], 2*main["direction"]) >= .95*8*d.N and
              not changes["baseline"]["right -> withheld"])
    return dict(totals=stats, by_family=by_family, changes=changes, intervals=vs, passed=passed,
                reasons=Counter(out.previous.reason+" -> "+out.decision.reason for _,_,out in items),
                extra_reads=sum(out.gap is not None for _,_,out in items))


def evaluate(folder=RECORDS):
    rows, guards, records, raw, checks, repeated = load(folder)
    memory = d.history()[0]
    probes = probe_votes(raw)
    numerical = audit(rows, records, raw, checks, repeated, memory)
    controls = Counter()
    def forbidden(*_):
        raise AssertionError("model called on a structural case")
    for bus, body, expected in guards:
        reply = r.decide(memory, bus, body, forbidden, forbidden, {}).decision
        assert (reply.time or reply.status) == expected
        controls[reply.status] += 1
    results = dict(audit=numerical, controls=controls, probes=probes)
    traces = []
    for panel in d.PANELS:
        items = []
        for i, row in enumerate(rows):
            if row["panel"] == panel:
                choices, out = run(d.parse(row), records[i], probes, memory)
                items.append((row, choices, out))
                traces.append((i, choices, e.asdict(out)))
        results[panel] = summarize(items)
    results["traces"] = e.digest(traces)
    results["passed"] = (numerical["passed"] and all(results[p]["passed"] for p in d.PANELS)
                          and results["rewrite"]["intervals"]["baseline"][1] > 0)
    return results


if __name__ == "__main__":
    print(e.compact(evaluate(Path(sys.argv[1]) if len(sys.argv)>1 else RECORDS)))
