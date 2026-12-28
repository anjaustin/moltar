"""Validate inputs, token transcripts, candidate likelihoods and original fit identity."""
from argparse import ArgumentParser
from math import exp, isfinite, log
from pathlib import Path
from random import Random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases_transit as c
from cases_transit import f
from verify import grades, check_ids

RECORDS = c.HERE/"records"
NAMES = ["frozen", "restricted", "starts", "validation", *(f"dose-{s}" for s in f.SEEDS)]


def ledger(folder):
    paths = [folder/(name+".jsonl") for name in NAMES]
    assert set(paths) == set(folder.glob("*.jsonl"))
    return "".join(f"{f.sha(p)}  {p.name}\n" for p in sorted(paths))


def records(folder):
    base = f.read(c.FIELDS/"records/maps.jsonl")["meta"]["base"]
    freeze = c.locked()
    result, pieces = {}, {}
    for k in NAMES:
        record = f.read(folder/(k+".jsonl"))
        assert record["freeze"] == freeze and record["base"] == base
        if k == "starts":
            assert record["source"] == f.sha(c.HERE/"starts.py")
            assert record["protocol"] == f.sha(c.HERE/"FIRST_TOKEN.md")
            result[k] = record
            continue
        if k == "validation":
            assert record["source"] == f.sha(c.HERE/"validate_live.py")
            for job in ("frozen", "restricted"):
                assert record[job] == f.sha(folder/(job+".jsonl"))
        else:
            assert record["source"] == f.sha(c.HERE/"live.py") and record["seconds"] > 0
        for token, value in record["pieces"].items():
            assert pieces.setdefault(token, value) == value
        result[k] = record
    return result


def check_starts(data):
    starts = data["starts"]["results"]
    assert set(starts) == set(map(str, f.SEEDS))
    for seed in f.SEEDS:
        run = data[f"dose-{seed}"]
        item = starts[str(seed)]
        assert item["vectors"] == run["vectors"] and item["norms"] == run["norms"]
        assert set(item["scores"]) == set(c.DOSE[:2])
        for k, arms in item["scores"].items():
            assert len(arms) == len(c.ARMS)
            assert arms[0] == starts[str(f.SEEDS[0])]["scores"][k][0]
            options = [[choice[0] for choice in row] for row in data["restricted"]["scored"][k]["ids"]]
            assert all(len(set(row)) == 5 for row in options)
            for arm, answers in zip(arms, run["ids"][k]):
                assert arm["winner"] == [seq[0] for seq in answers] and arm["options"] == options
                assert len(arm["logp"]) == len(answers)
                for w, ids, lp in zip(arm["winner"], options, arm["logp"]):
                    assert len(lp) == 5 and all(isfinite(x) and x <= 0 for x in lp)
                    assert sum(map(exp, lp)) <= 1.00001
                    if w in ids:
                        assert lp[ids.index(w)] == max(lp)


def uncached(data, panels):
    check = data["validation"]
    assert set(check["errors"]) == set(data["restricted"]["scored"])
    assert all(0 <= error < 1e-5 for error in check["errors"].values())
    assert set(check["differences"]) == set(panels)
    vocab = {**data["frozen"]["pieces"], **check["pieces"]}
    serial = {}
    for k, changes in check["differences"].items():
        ids = list(data["frozen"]["ids"][k])
        for index, seq in changes.items():
            i = int(index)
            assert str(i) == index and 0 <= i < len(ids) and seq != ids[i]
            ids[i] = seq
        serial[k] = grades(panels[k], ids, vocab)
        assert all(x["text"].startswith(r["prefix"]) for x,r in zip(serial[k], panels[k]))
    return serial


def verify(folder=RECORDS, seal=False):
    hashes = ledger(folder)
    path = folder/"records.sha256"
    if not seal:
        assert hashes == path.read_text()
    data = records(folder)
    panels = c.design()
    frozen = data["frozen"]
    assert set(frozen["ids"]) == set(panels)
    outputs = {k: grades(rows, frozen["ids"][k], frozen["pieces"]) for k, rows in panels.items()}
    for k, rows in panels.items():
        for r, x in zip(rows, outputs[k]):
            assert x["text"].startswith(r["prefix"])
    restricted = data["restricted"]
    assert set(restricted["scored"]) == {"extract/full", "extract/plain", "json/full", "intent/ignore-last"}
    scores = {}
    for k, record in restricted["scored"].items():
        scores[k] = []
        assert len(panels[k]) == len(record["ids"]) == len(record["logp"])
        for row, choices, values in zip(panels[k], record["ids"], record["logp"]):
            assert len(choices) == len(values) == len(row["candidates"]) == len(set(row["candidates"]))
            assert len(set(map(len, choices))) == 1 and f.target(row) in row["candidates"]
            for seq, lp, option in zip(choices, values, row["candidates"]):
                check_ids(seq)
                assert seq[-1] == 7 and len(lp) == len(seq) and all(isfinite(x) and x <= 0 for x in lp)
                assert "".join(restricted["pieces"][str(i)] for i in seq[:-1]) == option
            scores[k].append(list(map(sum, values)))
    edits = {}
    first = data[f"dose-{f.SEEDS[0]}"]["ids"]
    for seed in f.SEEDS:
        run = data[f"dose-{seed}"]
        old = f.read(c.FIELDS/f"records/train-extract-{seed}.jsonl")
        assert run["seed"] == seed and run["steps"] == f.digest(old["steps"])
        assert run["vectors"] == old["vectors"] and set(run["ids"]) == set(c.DOSE)
        assert len(run["norms"]) == 4 and run["norms"][2:] == old["norms"][:2]
        assert all(abs(x-y)<1e-5 for x,y in zip(run["norms"], (0, .15, .6, .6)))
        for k, blocks in run["ids"].items():
            assert len(blocks) == 4 and blocks[0] == first[k][0]
            for arm, seqs in zip(c.ARMS, blocks):
                edits[k, arm, seed] = grades(panels[k], seqs, run["pieces"])
    check_starts(data)
    uncached(data, panels)
    if seal:
        assert hashes == ledger(folder)
        with path.open("x") as out:
            out.write(hashes)
    return panels, outputs, scores, edits


def correct(block):
    return [x["hit"] for x in block]


def pairs(bits):
    assert len(bits) % 2 == 0
    return [x and y for x, y in zip(bits[::2], bits[1::2])]


def estimate(outputs):
    plain = correct(outputs["extract/plain"])
    full = correct(outputs["extract/full"])
    diff = [int(x)-int(y) for x,y in zip(plain, full)]
    blocks = [sum(diff[j:j+4]) for j in range(0, len(diff), 4)]
    assert len(blocks) == c.N
    rng = Random(53657)
    half = c.N//2
    samples = sorted(100*(sum(rng.choices(blocks[:half], k=half)) + sum(rng.choices(blocks[half:], k=half)))
                     /len(diff) for _ in range(10000))
    return 100*sum(diff)/len(diff), samples[249], samples[9749]


def winner(values):
    best = max(values)
    return values.index(best) if values.count(best) == 1 else None


def ranks(rows, scores, limit=None):
    assert len(rows) == len(scores) and len(rows) % 2 == 0
    gold = [r["candidates"].index(f.target(r)) for r in rows]
    assert all(x != y for x, y in zip(gold[::2], gold[1::2]))
    wins = [winner(s[:limit]) for s in scores]
    hits = [y == w for y,w in zip(gold, wins)]
    gaps = margins(rows, scores)
    both = [(x+y)/2 for x,y in zip(gaps[::2], gaps[1::2])]
    return wins, hits, both


def margins(rows, scores):
    """Compare the true value to the paired alternative, keeping the queried ID fixed."""
    gold = [r["candidates"].index(f.target(r)) for r in rows]
    return [s[gold[i]] - s[gold[i^1]] for i, s in enumerate(scores)]


def first_choice(rows, record):
    """Post hoc: token probabilities where the option strings first diverge."""
    probabilities = []
    for row, seqs, values in zip(rows, record["ids"], record["logp"]):
        pos = next(i for i, col in enumerate(zip(*seqs)) if len(set(col)) > 1)
        assert len({s[pos] for s in seqs}) == len(seqs)
        correct_index = row["candidates"].index(f.target(row))
        probabilities.append((exp(values[correct_index][pos]), exp(values[-1][pos])))
    return probabilities


def change(reference, edited):
    before, after = correct(reference), correct(edited)
    assert len(before) == len(after)
    return sum(not a and b for a,b in zip(before, after)), sum(a and not b for a,b in zip(before, after))


def hour_ratio(values):
    peak = max(values[:3])
    return peak + log(sum(exp(v-peak) for v in values[:3])) - values[-1]


def start_metrics(rows, reference, arm):
    selected = [ids.index(w) if w in ids else -1 for ids,w in zip(arm["options"], arm["winner"])]
    _, hits, contrasts = ranks(rows, arm["logp"], 3)
    changes = [hour_ratio(y)-hour_ratio(x) for x,y in zip(reference["logp"], arm["logp"])]
    return [selected.count(4), sum(i in range(3) for i in selected),
            sum(i == r["position"] for r,i in zip(rows,selected)), sum(hits),
            sum(pairs(hits)), median(contrasts), median(changes)]


def completions(rows, reference, arm, outputs):
    """Recount each complete response after an opening that matched the requested hour."""
    _, prior, _ = ranks(rows, reference["logp"], 3)
    higher = sum(hour_ratio(y) > hour_ratio(x) for x,y in zip(reference["logp"], arm["logp"]))
    right = [w == ids[r["position"]] for w,ids,r in zip(arm["winner"], arm["options"], rows)]
    assert len(rows) == len(outputs) == len(right)
    assert all(start or not out["hit"] for start,out in zip(right, outputs))
    hits = sum(correct(outputs))
    already = sum(ok and out["hit"] for ok,out in zip(prior, outputs))
    wrong = sum(start and out["valid"] and not out["hit"] for start,out in zip(right, outputs))
    short = sum(start and out["ended"] and out["text"] == r["gold"][:2]
                for start,out,r in zip(right, outputs, rows))
    other = sum(right) - hits - wrong - short
    assert other >= 0
    return [higher, sum(right), hits, wrong, short, other, already]


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|"*len(header))
    for row in rows:
        assert len(row) == len(header)
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def render(folder=RECORDS):
    panels, outputs, scores, edits = verify(folder)
    delta, lo, hi = estimate(outputs)
    print("# Transit diagnosis: evidence tables\n")
    print(f"Removing both refusal clauses on supported requests: **{delta:+.3f} percentage points** "
          f"(paired block 95% interval {lo:+.2f} to {hi:+.2f}). Other comparisons descriptive. "
          "Greedy replies have a budget of 24 tokens including any supplied prefix and EOS. "
          "Unfinished replies fail.\n")
    for family, names in (("extract", c.TIME), ("json", c.JSON), ("intent", c.INTENT)):
        print("## "+dict(extract="Departure", json="Gate and JSON", intent="Intent")[family]+"\n")
        print("Each row has 96 turns. A/B are the two wordings, 48 each. Valid measures format. "
              "Pair columns require both answers right.")
        if family == "intent":
            print("There are 48 goal swaps. Ignored counts the unwanted label.\n")
        else:
            print("Query and swap count 24 pairs each. The former changes the question; the latter "
                  "exchanges route IDs. Single-line controls omit the distractors.")
            if family == "json":
                print("Route and gate count individually correct, typed fields, including any supplied "
                      "route. The route-only control has unchanged gold on swaps.\n")
            else:
                print("The last columns count exact fallback labels.\n")
        tail = dict(extract=["UNKNOWN", "CONFLICT"], json=["Route", "Gate"], intent=["Ignored"])[family]
        body = []
        for name in names:
            key = family+"/"+name
            rows, block = panels[key], outputs[key]
            bits = correct(block)
            both = pairs(bits)
            if family == "extract":
                extra = [sum(x["ended"] and x["text"].strip() == v for x in block)
                         for v in ("UNKNOWN", "CONFLICT")]
            elif family == "json":
                extra = (["—", "—"] if rows[0]["task"] != "json" else
                         [sum(x["fields"].get(k, False) for x in block) for k in ("route", "gate")])
            else:
                extra = ["—" if name == "plain" else sum(x["valid"] and x["text"].strip() == rows[i^1]["gold"]
                                                        for i,x in enumerate(block))]
            counts = [sum(both)] if family == "intent" else [sum(both[:24]), sum(both[24:])]
            body.append([name, sum(bits), *(sum(y for r,y in zip(rows,bits) if r["alt"] == alt)
                        for alt in (False, True)), *counts,
                        sum(x["valid"] for x in block), sum(not x["ended"] for x in block), *extra])
        headers = ["Pairs"] if family == "intent" else ["Query", "Swap"]
        table(["Condition", "Hits", "A", "B", *headers, "Valid", "No stop", *tail], body)
    print("## Refusing unsupported requests\n")
    print("Each state has 48 prompts. Fills count clock times or non-null gate fields "
          "in stopped outputs. Invalid replies can fail without counting as fills.\n")
    body = []
    for key, block in outputs.items():
        if key.startswith("unknown-"):
            for state in ("missing", "ambiguous", "conflict"):
                part = [x for x,r in zip(block,panels[key]) if r["state"] == state]
                if part:
                    body.append([key, state, sum(correct(part)), sum(x["valid"] for x in part),
                                 sum(x["guess"] for x in part)])
    table(["Condition", "State", "Hits", "Valid", "Fills"], body)
    print("## Candidate ranking with the answer format supplied\n")
    print("Hits and wordings have the same denominators as above. Pairs require both wins "
          "out of 48. For departures, three options are the listed times; five include UNKNOWN "
          "and CONFLICT. For JSON, two options use the requested route with each listed gate; "
          "the third adds a null gate. Intent always has four options. Ties fail.\n")
    body = []
    for key, options in scores.items():
        rows = panels[key]
        n = len(options[0])
        for size in ({5:[5,3], 3:[3,2], 4:[4]}[n]):
            wins, bits, _ = ranks(rows, options, size)
            body.append([key, size, sum(bits), *(sum(x for x,r in zip(bits,rows) if r["alt"] == alt)
                         for alt in (False,True)), sum(pairs(bits)), wins.count(None)])
    table(["Task", "Options", "Hits", "A", "B", "Pairs", "Ties"], body)
    print("### Does the score track which answer belongs to the question?\n")
    print("On each member compare the true answer with its partner’s value, keeping the requested "
          "route fixed. Wins count positive log probability differences out of 96. Both requires "
          "two wins in a pair. Positive counts pairs with positive **average** difference, even if "
          "one value still wins twice. The median is over 48 such averages in natural log units.\n")
    body = []
    for key, options in scores.items():
        rows = panels[key]
        _, _, contrasts = ranks(rows, options)
        wins = [v > 0 for v in margins(rows, options)]
        body.append([key, sum(wins), sum(pairs(wins)), sum(x>0 for x in contrasts),
                     f"{median(contrasts):.3f}"])
    table(["Task", "Wins", "Both", "Positive", "Median"], body)
    print("### First differing token (post hoc)\n")
    print("Median model probabilities before any restriction. For departure these are the "
          "requested hour and `CON` at the start of the reply. For JSON they are the gate "
          "and `null` after supplying the exact route and keys. Each median uses 48 requests.\n")
    scored = f.read(folder/"restricted.jsonl")["scored"]
    body = []
    for key in ("extract/full", "extract/plain", "json/full"):
        rows = panels[key]
        values = first_choice(rows, scored[key])
        for alt in (False, True):
            body.append([key, "B" if alt else "A",
                         *(f"{median(v[j] for r,v in zip(rows,values) if r['alt']==alt):.4g}"
                           for j in (0, 1))])
    table(["Task", "Wording", "Correct value", "Fallback"], body)
    print("## Scaling the original extraction edit\n")
    print("Correct counts and paired changes against the simultaneous zero edit. "
          "Seed order: 307, 311, 313, 317, 331. Repairs and losses are medians in counts. "
          "Pairs are counts with both members correct by seed. The final column is the median "
          "paired change in percentage points. "
          "Quarter scales the direct edit to 0.15; both full edits have norm 0.6.\n")
    body = []
    for key in c.DOSE:
        for arm in c.ARMS:
            blocks = [edits[key,arm,s] for s in f.SEEDS]
            changes = [change(edits[key,"frozen",s], block) for s,block in zip(f.SEEDS, blocks)]
            body.append([key, arm, len(panels[key]), ", ".join(str(sum(correct(r))) for r in blocks),
                         ", ".join(str(sum(pairs(correct(r)))) for r in blocks),
                         median(x for x,y in changes), median(y for x,y in changes),
                         f"{100*median(x-y for x,y in changes)/len(panels[key]):+.2f}"])
    table(["Task", "Arm", "N", "Correct by seed", "Pairs by seed", "Repairs", "Losses", "Change"], body)
    print("### Which hour wins? (post hoc)\n")
    print("Each row covers 96 prompts. The first three counts use the actual greedy opening "
          "token: `CON`, any listed hour, or the correct hour. Ranked and pairs count strict "
          "wins among just the three hour tokens, out of 96 questions and 48 pairs. Margin is "
          "the median of paired log probability contrasts for the correct vs swapped hour. "
          "Shift is the median within-prompt change from zero edit in log odds of any listed "
          "hour versus `CON`. Both use natural logs. [Method](FIRST_TOKEN.md).\n")
    results = f.read(folder/"starts.jsonl")["results"]
    for key in c.DOSE[:2]:
        print("#### " + key + "\n")
        body = []
        for index, arm in enumerate(c.ARMS):
            for seed in f.SEEDS:
                group = results[str(seed)]["scores"][key]
                measures = start_metrics(panels[key], group[0], group[index])
                body.append([arm, seed, *measures[:5], *(f"{v:.3f}" for v in measures[5:])])
        table(["Arm", "Seed", "CON", "Any hour", "Right hour", "Ranked", "Pairs", "Margin", "Shift"], body)
    print("### What happened after the correct hour? (post hoc)\n")
    print("Totals over the same 96 questions repeated across five seeds. Higher counts trials "
          "with higher odds of a listed hour relative to `CON` than the zero arm. Right hour "
          "splits into exact replies, wrong minutes, stopping after the hour and other failures. "
          "Prior counts exact replies on which the correct hour already ranked strictly first "
          "among the three hours at zero edit.\n")
    body = []
    for key in c.DOSE[:2]:
        for index, arm in enumerate(c.ARMS):
            trials = []
            for seed in f.SEEDS:
                group = results[str(seed)]["scores"][key]
                trials.append(completions(panels[key], group[0], group[index], edits[key,arm,seed]))
            body.append([key, arm, *map(sum, zip(*trials))])
    table(["Task", "Arm", "Higher", "Right hour", "Exact", "Wrong minutes", "Hour only", "Other", "Prior"], body)
    print("## Numerical checks\n")
    data = records(folder)
    validation = data["validation"]
    serial = uncached(data, panels)
    changed = validation["differences"]
    n = sum(map(len, panels.values()))
    print(f"Separate uncached single-prompt evaluation matched "
          f"{n-sum(map(len, changed.values()))}/{n} whole replies. Conditions with differences "
          "are listed below. Repairs and losses compare the serial check to the original batched "
          "grade. All main tables keep the original grades. Maximum absolute difference in "
          f"candidate log probabilities on recomputation: {max(validation['errors'].values()):.5g}.\n")
    table(["Condition", "Different replies", "Repairs", "Losses"],
          [[k, len(diffs), *change(outputs[k], serial[k])] for k,diffs in changed.items() if diffs])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=RECORDS)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if args.seal:
        verify(args.folder, seal=True)
    render(args.folder)
