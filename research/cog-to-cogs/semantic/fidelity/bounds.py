"""Finite information bounds on the sealed red-team cases. No model calls."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "redteam"))
import scenes

w, o = scenes.w, scenes.o
FREEZE = "25dc21183d5e412461ca69706b94a07054f262b2998a6f89a235fb2c6a12814d"
SEAL = "ff02d017ad8943d4c0089b9851c7b52cf4d61a61980aabbacd526e74384364ce"
DEFAULT = scenes.z.OUT.parent / "semantic-red-evidence.zip"
EXPORT = "4e256d374a037be87eef0333593eec4ebf9cdec34fc16a2cea2a14d466660644"


def digest(data):
    return sha256(data).hexdigest()


def archived(path, groups):
    records = {}
    with ZipFile(path) as z:
        def read(name, expected):
            data = z.read("moltar-semantic-red/build/cog-to-cogs/semantic-red/" + name)
            assert digest(data) == expected, name
            return json.loads(data)

        files = read("records.lock", SEAL)
        frozen = read("freeze.json", FREEZE)
        assert files["freeze.json"] == FREEZE
        for key, checksum in w.manifest(groups).items():
            assert checksum == frozen["phases"][key], key
            name = f"phone/{key}.json"
            records[key] = read(name, files[name])
    return records


def replay(groups):
    """Reconstruct controlled observations without the private archive or DROP."""
    import score_red
    export = (scenes.z.HERE / "results.json").read_bytes()
    assert digest(export) == EXPORT
    frozen = json.loads(export)
    assert frozen["freeze"] == FREEZE and frozen["seal"] == SEAL
    for key, checksum in w.manifest(groups).items():
        assert checksum == frozen["phases"][key], key
    with TemporaryDirectory() as folder:
        root = Path(folder)
        scenes.m.test_context.build(root)
        reader = scenes.m.Run(root)
        records = {}
        for g in groups:
            key = w.label(g)
            rec = reader.phase(g)
            assert score_red.v.observation(rec) == frozen["observations"][key], key
            records[key] = rec
        assert not (root / "stderr").read_bytes()
    return records


def load(path):
    """Check each observation and the regenerated inputs and targets used below."""
    groups = [*scenes.common(), *scenes.delivery(), *scenes.load_limit()]
    cases = {w.label(g): g for g in groups}
    records = replay(groups) if path is None else archived(path, groups)
    for key, g in cases.items():
        docs = records[key]["loaded"]
        assert len(docs) == len(g["writes"])
        for x, d in zip(g["writes"], docs):
            assert digest(x["wire"]["text"].encode()) == d["source"]
            if x.get("rows") is not None:
                assert x["rows"] == d["rows"]
    return cases, records


def ceilings(samples):
    """Group indistinguishable inputs. None means there is no settled target."""
    groups = defaultdict(list)
    for obs, value, proof in samples:
        groups[obs].append((value, proof))
    n_value, n_proof = 0, 0
    for members in groups.values():
        values, proofs = map(set, zip(*members))
        if len(values) == 1 and None not in values:
            n_value += len(members)
            if len(proofs) == 1 and None not in proofs:
                n_proof += len(members)
    return dict(requests=sum(map(len, groups.values())), classes=len(groups),
                stable_values=n_value, stable_with_witnesses=n_proof)


def slices(text, rows):
    """Partition bytes at actual event spans. Preserve boundaries, including gaps."""
    start = 0
    inside, outside = [], []
    for _, b, e, *_ in rows:
        assert start <= b < e <= len(text)
        inside.append(text[b:e])
        outside.append(text[start:b])
        start = e
    outside.append(text[start:])
    assert b"".join(a+b for a, b in zip(outside, inside)) + outside[-1] == text
    return tuple(inside), tuple(outside)


def games(cases, records):
    samples = defaultdict(list)
    texts = set()
    for family in scenes.FAMILIES:
        game, structured = [family + mode + "-1" for mode in ("game", "record")]
        g, ref = cases[game], cases[structured]
        for j, x in enumerate(g["writes"]):
            text = x["wire"]["text"].encode()
            texts.add(text)
            assert text == ref["writes"][j]["wire"]["text"].encode()
            rows = tuple(map(tuple, records[game]["loaded"][j]["rows"]))
            typed = tuple(map(tuple, records[structured]["loaded"][j]["rows"]))
            assert rows[0][0] == "imported" and rows[0][2] == len(text)
            events = rows[1:]
            inside, outside = slices(text, events)
            visible = dict(events=events, header=rows, inside=(events, inside),
                           outside=(events, outside), both=(events, inside, outside),
                           structured=typed, source=text)
            reference = ref["writes"][j]["rows"]
            worlds = list(o.worlds(reference))
            questions = [q for q in g["queries"][6*j:6*j+6] if q["wire"]["op"]=="explain"]
            assert len(questions) == 4
            for q in questions:
                assert q["book"] == x["wire"]["id"]
                target = q["want"]
                op = target["op"]
                possible = {int(len(xs) >= target["limit"]) if op == "at_least"
                            else o.numeric(op, xs)[0] for xs in worlds}
                value = next(iter(possible)) if len(possible) == 1 else None
                proof = None
                if target["decision"] == "supported":
                    assert target["value"] == value
                    proof = tuple(q["offsets"])
                for view, features in visible.items():
                    samples[view].append(((q["wire"]["text"], features), value, proof))
    return dict(distinct_texts=len(texts), views={k: ceilings(v) for k,v in samples.items()})


def delivery(cases, records):
    samples, identified = [], []
    for step in range(3):
        a, b = (f"{name}Pass-{step}" for name in ("new","old"))
        for k in ("writes","queries"):
            assert [x["wire"] for x in cases[a][k]] == [x["wire"] for x in cases[b][k]]
        assert records[a]["digest"] == records[b]["digest"]
        assert records[a]["loaded"] == records[b]["loaded"]
    for key, origin in (("newPass-2", "new"), ("oldPass-2", "retry")):
        for x in cases[key]["queries"]:
            if x["wire"]["op"] != "explain":
                continue
            target = x.get("alternative", x["want"])
            value = target["value"]
            proof = tuple(target["basis"][:4]) if value is not None else None
            # History and scope coincide across worlds; only the external
            # interpretation (new observation versus retry) differs.
            obs = x["book"], x["wire"]["text"]
            samples.append((obs, value, proof))
            identified.append(((obs, origin), value, proof))
    return dict(delivered=ceilings(samples), with_trusted_origin=ceilings(identified))


def equal_sets(items):
    """For each complete world, a bit set of worlds giving the same result."""
    groups = defaultdict(int)
    for i,x in enumerate(items):
        groups[x] |= 1 << i
    return tuple(groups[x] for x in items)


def partial_states(n):
    """Each ruling is unknown, counted or void. Visit each partial state once."""
    all_worlds = (1 << (1 << n)) - 1
    yes = [sum(1 << j for j in range(1 << n) if j & (1 << i)) for i in range(n)]

    def expand(i, known, worlds):
        if i == n:
            yield known, worlds
            return
        yield from expand(i+1, known, worlds)
        yield from expand(i+1, known | (1 << i), worlds & yes[i])
        yield from expand(i+1, known | (1 << i), worlds & ~yes[i])
    yield from expand(0, 0, all_worlds)


@lru_cache(None)
def profile(n, partitions):
    """Measure fixed-order guarantees and an upper bound for any adaptive order."""
    full = (1 << (1 << n)) - 1
    certificates = [[0]*(n+1) for _ in partitions]
    best = [[0]*(len(partitions)+1) for _ in range(n+1)]
    prefix = [Counter() for _ in range(n+1)]
    one = {}
    visited = 0
    for known, worlds in partial_states(n):
        visited += 1
        k = bin(known).count("1")
        first = (worlds & -worlds).bit_length()-1
        settled = []
        for j, same in enumerate(partitions):
            if not worlds & ~same[first]:
                certificates[j][k] |= worlds
                settled.append(j)
        best[k][len(settled)] |= worlds
        if known == (1 << k)-1:
            prefix[k][len(settled)] += bin(worlds).count("1")
        if k == 1:
            one[known.bit_length()-1, int(bool(first & known))] = tuple(settled)
    assert visited == 3**n
    minimum = []
    for counts in certificates:
        assert counts[-1] == full
        prior = 0
        hist = []
        for worlds in counts:
            assert not prior & ~worlds
            hist.append(bin(worlds ^ prior).count("1"))
            prior = worlds
        minimum.append(hist)
    upper = []
    for possible in best:
        covered = 0
        for score in reversed(range(len(possible))):
            covered |= possible[score]
            if covered == full:
                upper.append(score)
                break
    assert all(sum(p.values()) == 1 << n for p in prefix)
    return minimum, prefix, upper, one


@lru_cache(None)
def additional_questions(masks):
    """Worst-case yes/no queries for the membership of individual plays."""
    if len(masks)==1:
        return 0
    splits = []
    for i in range(max(masks).bit_length()):
        yes = tuple(m for m in masks if m & (1 << i))
        no = tuple(m for m in masks if not m & (1 << i))
        if yes and no:
            splits.append(max(additional_questions(yes), additional_questions(no)))
    return 1 + min(splits)


def future(events, signatures, pending):
    """Can a new question distinguish worlds whose 13 current values agree?"""
    groups = defaultdict(list)
    for mask,values in enumerate(zip(*signatures)):
        groups[values].append(mask)
    totals = Counter(worlds=len(events), classes=len(groups))
    example = None
    differences = set()
    depth = 0
    for values, masks in groups.items():
        if len(masks)>1:
            totals["ambiguous_worlds"] += len(masks)
            depth = max(depth, additional_questions(tuple(masks)))
            differences.update(left ^ right for i,left in enumerate(masks) for right in masks[:i])
        for i,k in enumerate(pending):
            counts = [sum(j!=k for j,_ in events[m]) for m in masks]
            totals["new_questions"] += len(masks)
            if len(set(counts))>1:
                totals["undetermined"] += len(masks)
                if example is None:
                    other = next(j for j,v in enumerate(counts) if v!=counts[0])
                    example = dict(values=values, exclude=i,
                                   included=[[b for b in range(len(pending)) if m & (1<<b)]
                                             for m in (masks[0],masks[other])],
                                   new_counts=[counts[0],counts[other]])
    witnesses = {tuple(j for j,_ in xs) for xs in events}
    totals["count_witness_classes"] = len(witnesses)
    return totals, example, depth, differences


def next_ruling(table, ops):
    """Pool only states where the identical new ruling is possible."""
    groups = defaultdict(list)
    for state, current in table.items():
        for i, status in enumerate(state):
            if status == "?":
                for ruling in "+-":
                    updated = state[:i] + ruling + state[i+1:]
                    groups[current, i, ruling].append(table[updated][1])
    affected = Counter()
    ambiguous = 0
    for outputs in groups.values():
        if len(set(outputs)) == 1:
            continue
        ambiguous += len(outputs)
        for op, replies in zip(ops, zip(*outputs)):
            if len(set(replies)) > 1:
                affected[str(op)] += len(outputs)
    return dict(transitions=sum(map(len, groups.values())), ambiguous=ambiguous,
                affected_questions=affected)


def continuations(rows, pending, ops, original):
    """Hypothetical partial rulings for the first East game, with fixed row IDs."""
    # The reference calculator expects a single section with local references.
    # Copy it and convert its answers back to the original row numbers.
    east = [row.copy() for row in rows[2:]]
    for row in east:
        if row[5]:
            row[5] -= 2
    positions = {row[5]+2: i for i, row in enumerate(east) if row[0] == "pending"}
    assert set(positions) == set(pending)
    kinds = {"?": "pending", "+": "counts", "-": "void"}
    table, bounds = {}, set()
    for symbols in product(kinds, repeat=len(pending)):
        for k, symbol in zip(pending, symbols):
            east[positions[k]][0] = kinds[symbol]
        decisions = []
        for op in ops:
            value, ids, reason = o.sufficient(east, op)
            decisions.append((value, tuple(i+2 for i in ids), reason))
        worlds = list(o.worlds(east))
        low, high = min(worlds, key=len), max(worlds, key=len)
        bounds.add(tuple(tuple(i+2 for i, _ in xs) for xs in (low, high)))
        table["".join(symbols)] = ((len(low), len(high)), tuple(decisions))

    initial = tuple((a["value"], tuple(a["basis"][4]), a["reason"]) for a in original)
    assert table["?"*len(pending)][1] == initial
    # In each count probe, exclude every optional play except the named one.
    # The three possible replies distinguish counted, void and still pending.
    probes = set()
    for state in table:
        replies = []
        for i, symbol in enumerate(state):
            probe = "-"*i + symbol + "-"*(len(state)-i-1)
            replies.append(table[probe][1][ops.index("count")][0])
        probes.add(tuple(replies))
    assert len(probes) == len(bounds) == len(table)
    assert table["?-+?----"] == table["??+-----"]
    example = {}
    for before in ("?-+?----", "??+-----"):
        after = "-" + before[1:]
        example[before] = dict(interval_before=table[before][0], interval_after=table[after][0],
                               first_after=table[after][1][ops.index("first")])
    current = Counter(table.values())
    return dict(states=len(table), present_classes=len(current), largest_class=max(current.values()),
                count_probe_classes=len(probes), bound_witness_classes=len(bounds),
                example=example, **next_ruling(table, ops))


def rulings(cases, records):
    ops = (*o.OPS, 1, 29, 30, 37, 38, 999)
    g = cases["limit-0"]
    raw = records["limit-0"]
    totals = {str(op):[0]*9 for op in ops}
    initial, single, guarantees, cache = Counter(), Counter(), Counter(), Counter()
    example = None
    differences, depths = set(), Counter()
    for j,x in enumerate(g["writes"]):
        rows = x["rows"]
        assert len(rows) == 64 and rows[2][0] == "closed"
        pending = sorted(row[5] for row in rows if row[0]=="pending")
        assert len(pending)==len(set(pending))==8
        for i,k in enumerate(pending):
            assert x["wire"]["text"][rows[k][1]:].startswith(f"Play {i:02}: ")
        ruled = {a[5] for a in rows if a[0] in ("void","pending")}
        sure = {i for i,row in enumerate(rows) if i>2 and row[0]=="made" and i not in ruled}
        events = []
        for mask in range(256):
            included = sure | {k for i,k in enumerate(pending) if mask & (1 << i)}
            events.append([(k,rows[k][-1]) for k in sorted(included)])
        assert len(sure)==29
        if j == 0:
            assert x["wire"]["id"] == "g0"
            updates = continuations(rows, pending, ops, raw["answers"][:len(ops)])
        partitions, signatures = [], []
        for i,op in enumerate(ops):
            ref = g["queries"][15*j+i]
            assert ref["wire"]["text"] == o.prompt(op,"Game East")
            obs = raw["answers"][15*j+i]
            assert all(obs[k] == v for k, v in ref["want"].items())
            if isinstance(op,int):
                # With independent optional plays, the all-unknown-void
                # completion supplies common witnesses for any forced yes.
                outcomes = [(int(len(xs)>=op),()) for xs in events]
            else:
                outcomes = [(v,tuple(ids)) for v,ids in (o.numeric(op,xs) for xs in events)]
            partitions.append(equal_sets(outcomes))
            signatures.append([v for v,_ in outcomes])
            stable = len(set(outcomes)) == 1
            assert stable == (obs["decision"]=="supported")
            if stable:
                assert outcomes[0][0] == obs["value"]
                if not isinstance(op,int):
                    assert outcomes[0][1] == tuple(obs["basis"][4])
            initial["values"] += len({v for v,_ in outcomes})==1
            initial["proofs"] += stable
        summary, pair, depth, diffs = future(events, signatures, pending)
        cache.update(summary)
        differences.update(diffs)
        depths[depth] += 1
        if pair and example is None:
            example = dict(pair, book=x["wire"]["id"], operations=ops,
                           pending_yards=[rows[k][-1] for k in pending])
        counts, prefix, upper, one = profile(8,tuple(partitions))
        for op,hist in zip(ops,counts):
            for k,number in enumerate(hist):
                totals[str(op)][k] += number
        # Equality proves the fixed order attains the best possible
        # worst case, even if another policy could choose adaptively.
        lower = tuple(min(p) for p in prefix)
        assert tuple(upper) == lower
        guarantees[lower] += 1
        for (index,outcome),settled in one.items():
            extra = [str(ops[i]) for i in settled if not counts[i][0]]
            single[f"{index:02} {outcome}: "+",".join(extra)] += 1
    assert len(guarantees) == 1
    # A fixed list works iff it intersects the differing plays of every
    # pair with equal present values within each log.
    sufficient = [m for m in range(256) if all(m & delta for delta in differences)]
    sizes = Counter(bin(m).count("1") for m in sufficient)
    smallest = min(sizes)
    first = next(m for m in sufficient if bin(m).count("1") == smallest)
    return dict(logs=len(g["writes"]), initial=initial, minimum_disclosures=totals,
                continuations_g0=updates,
                future=dict(cache, example=example, adaptive_depth_per_log=depths,
                            fixed_sets_by_size=sizes, smallest_example=[i for i in range(8) if first & (1<<i)]),
                guaranteed_by_budget=next(iter(guarantees)), one_disclosure=single)


def analyze(path):
    cases,records = load(path)
    return dict(games=games(cases,records), bridge=delivery(cases,records),
                pending=rulings(cases,records))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)>2:
        sys.exit("usage: python3 -IB bounds.py [semantic-red-evidence.zip | --replay]")
    archive = Path(sys.argv[1]) if sys.argv[1:] else DEFAULT
    print(json.dumps(analyze(None if sys.argv[1:]==["--replay"] else archive),sort_keys=True,indent=2))
