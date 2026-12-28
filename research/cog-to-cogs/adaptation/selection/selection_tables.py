"""Regenerate the selection tables using only the archived observations."""
from math import exp, fsum, log
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as a
from recount import b, f


def table(header, body, *, last=False):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|"*len(header))
    for row in body:
        assert len(row) == len(header)
        print("| " + " | ".join(map(str,row)) + " |")
    if not last:
        print()


def across(values):
    return ", ".join(map(str, values))


def pp(x):
    return f"{x:+.2f}"


def bounds(pair):
    return "[" + across(map(pp,pair)) + "]"


def total(run, method, name, metric="pair", group=None):
    block, _ = a.counts(run, method, name, metric)
    return sum(block if group is None else block[group::2])


def primary(runs):
    print("## Decisions\n")
    print("Changes in percentage points, median of five paired seed differences. "
          "Positive means more correct pairs. Each pair tests the same bus before and after "
          "cycling the three IDs, holding times and their order fixed. "
          "The reference and shuffled columns compare with the named edit. Other changes "
          "compare with frozen. The protected comparison is secondary.\n")
    body = []
    for arm in ("select","protected"):
        q = a.assess(runs, arm)
        body.append([arm, pp(q["diff"]), bounds(q["ci"]), *(pp(q["controls"][k]) for k in ("reference","shuffled")),
                     *map(pp,q["separate"]), pp(q["familiar"]), pp(q["stable"]),
                     "pass" if q["selection"] else "fail", "pass" if q["usable"] else "fail"])
    table(["Arm","Held-out","95% interval","vs reference","vs shuffled","Distinct","Same","Familiar",
           "Reorder","Selection","Generation"],body)
    print("### Held-out comparisons\n")
    print("The primary comparison uses one question and its three possible clock strings. "
          "Joint uses three questions and a one-to-one constraint. Greedy is free generation. "
          "Intervals use the same 10,000 paired draws of seeds and whole boards. Only the "
          "first comparison determines the primary interval requirement.\n")
    body = []
    for arm, other, method, control in (
            ("select","frozen","rank","rank"), ("select","reference","rank","rank"),
            ("select","shuffled","rank","rank"), ("select","frozen","greedy","greedy"),
            ("frozen","frozen","joint","rank"), ("select","frozen","joint","joint"),
            ("protected","frozen","joint","joint")):
        vals = a.paired(runs,arm,other,method,control=control)
        body.append([arm+" "+method,other+" "+control,pp(a.delta(*vals)),bounds(a.interval(*vals))])
    table(["Method","Comparator","Pair change","95% interval"],body)
    print("### Select versus frozen by format\n")
    print("The primary comparison is the rank row for held-out pairs. Other intervals "
          "are descriptive. Use 288 turns or 144 pairs in each format.\n")
    body = []
    for name in ("familiar","rewrite"):
        for method in ("rank","greedy"):
            for metric in ("turn","pair"):
                series,n = a.paired(runs,"select",method=method,name=name,metric=metric)
                body.append([name,method,metric,across(f"{sum(row):+d}" for row in series),
                             pp(a.delta(series,n)),bounds(a.interval(series,n))])
    table(["Format","Method","Unit","Count change by seed","Change (pp)","95% interval"],body)


def wording(runs):
    print("## Matched questions in the two formats\n")
    print("Descriptive, using the same 48 test boards. Switch from bus-first prose to "
          "a time-first table with a header, line breaks and a rephrased question. "
          "The numbers, their order and the requested buses stay the same. The "
          "format comparison cannot separate these changes. Repairs and losses are "
          "turn counts, shown as separate medians over seeds. Changes and paired "
          "95% intervals are in percentage points.\n")
    body = []
    for method in a.METHODS:
        for arm in b.POLICIES:
            changes, series = [], []
            for seed in b.SEEDS:
                run = runs[arm,seed]
                changes.append(a.changes(run["familiar"][method],run["rewrite"][method]))
                first, n = a.counts(run,method,"familiar","turn")
                second, _ = a.counts(run,method,"rewrite","turn")
                series.append([y-x for x,y in zip(first,second)])
            body.append([method,arm,*map(median,zip(*changes)),pp(a.delta(series,n)),
                         bounds(a.interval(series,n))])
    table(["Method","Arm","Repairs /288","Losses /288","Change","95% interval"],body)


def selections(runs, name):
    training = name == "train"
    n = 32 if training else 48
    print("## " + {"train":"Training boards (in-sample)", "familiar":"Fresh, familiar wording",
                   "rewrite":"Fresh, held-out wording"}[name] + "\n")
    print(f"Counts out of {6*n} turns, {3*n} changed pairs, {3*n//2} pairs in each hour stratum, "
          f"{6*n} within-display query pairs, {2*n} complete displays and {n} blocks with all six correct. "
          "Entries are medians of counts. The last column lists changed-pair counts in seed order "
          "307, 311, 313, 317, 331. Frozen is identical in every run.\n")
    body = []
    for method in (("rank","joint") if training else a.METHODS):
        for arm in b.POLICIES:
            group = [runs[arm,s] for s in b.SEEDS]
            def amount(metric, stratum=None):
                return median(total(run,method,name,metric,stratum) for run in group)
            body.append([method,arm,amount("turn"),amount("pair"),amount("pair",0),amount("pair",1),
                         amount("query"),amount("display"),amount("all"),
                         across(total(run,method,name) for run in group)])
    table(["Method","Arm","Turns","Pairs","Distinct","Same","Query","Display","All six","Pairs by seed"],body)


def order(runs):
    print("## Moving intact lines\n")
    print("Same held-out request before and after reordering whole lines. Medians over "
          "five seeds. Both columns with correct counts have denominator 144.\n")
    body = []
    for method in a.METHODS:
        for arm in b.POLICIES:
            group = [runs[arm,s] for s in b.SEEDS]
            pairs = [total(r,method,"reorder") for r in group]
            body.append([method,arm,median(total(r,method,"reorder","turn") for r in group),
                         median(pairs),across(pairs),pp(a.delta(*a.paired(runs,arm,method=method,name="reorder")))])
    table(["Method","Arm","After","Both","Both by seed","Both vs frozen (pp)"],body)


def monitors(data, runs):
    print("## Free generation and interference\n")
    print("Counts are medians over seeds. Format includes incorrect but well-formed outputs. "
          "Listed requires a stopped reply exactly equal to one of the printed times. "
          "Unfinished replies always fail. Repairs and losses compare to the same frozen turns. "
          "Fallback rules appear only on full, missing and conflict. "
          "The last column counts unsupported clock times.\n")
    body = []
    for name in (*b.CORE, *b.MONITORS):
        for arm in b.POLICIES:
            blocks = [runs[arm,s][name] for s in b.SEEDS]
            replies = [block["replies"] for block in blocks]
            edits = [a.changes(runs["frozen",s][name]["greedy"],run["greedy"])
                     for s,run in zip(b.SEEDS,blocks)]
            n = len(replies[0])
            hits = [sum(block["greedy"]) for block in blocks]
            body.append([name,arm,n,across(hits),median(hits),
                         median(sum(x["valid"] for x in xs) for xs in replies),
                         median(sum(not x["ended"] for x in xs) for xs in replies),
                         median(sum(x["ended"] and x["text"].strip() in row["candidates"]
                                    for x,row in zip(xs, data[name])) for xs in replies)
                         if name in b.CORE else "—",
                         *(median(column) for column in zip(*edits)),
                         median(sum(x["guess"] for x in xs) for xs in replies)
                         if name in ("missing","conflict") else "—"])
    table(["Task","Arm","N","Hits by seed","Hits","Format","No stop","Listed","Repairs","Losses","Fills"],body)
    print("### Generation criteria\n")
    print("Percentage points vs frozen. Intent, gate and number columns count newly broken "
          "answers per 48 trials. Unsupported fills and correct refusals pool missing and "
          "conflicting cases (96 trials). The latter two columns are net changes.\n")
    body = []
    for arm in b.ARMS:
        effects = a.side_effects(runs, arm)
        body.append([arm, pp(a.delta(*a.paired(runs,arm,method="greedy",metric="turn"))),
                     pp(a.delta(*a.paired(runs,arm,method="greedy"))),
                     *(pp(effects[k]) for k in ("intent","gate","compare","guess","hit"))])
    table(["Arm","Held-out turns","Held-out pairs","Intent losses","Gate losses","Number losses",
           "Extra fills","Refusal change"],body)
    print("### Unresolved requests and failures to stop\n")
    print("For each seed, count correct fallback replies and unsupported clock times over "
          "the 96 unresolved requests. The last column counts unfinished replies over "
          "all 1,008 test turns. Seed order: 307, 311, 313, 317, 331.\n")
    body = []
    for arm in b.POLICIES:
        values = []
        for seed in b.SEEDS:
            run = runs[arm,seed]
            unresolved = [x for key in ("missing","conflict") for x in run[key]["replies"]]
            values.append([sum(x["hit"] for x in unresolved),sum(x["guess"] for x in unresolved),
                           sum(not x["ended"] for k in (*b.CORE,*b.MONITORS) for x in run[k]["replies"])])
        body.append([arm,*map(across,zip(*values))])
    table(["Arm","Correct fallback","Unsupported times","Unfinished (all turns)"],body)


def detail(data,runs):
    print("## How much did the scores change?\n")
    print("For each prompt, compare the correct time’s complete log probability with "
          "the strongest wrong one. The loss is the negative log probability of the right "
          "answer after normalizing over the three strings. Report means over questions, "
          "then medians over fits in natural log units. Ties are failed turns or displays. "
          "Round picks count selected `:00` or `:30` values on displays containing one. "
          "Exactly one third of the questions on such displays request it. The last column "
          "shows the median probability of writing any of the three listed times and "
          "then stopping: sum the three raw sequence probabilities for each question, "
          "take the median across questions and then across seeds. This diagnostic "
          "uses the exact token sequences, without whitespace variants.\n")
    body = []
    for key in ("train",*b.CORE):
        target = b.targets(data[key])
        for arm in b.POLICIES:
            stats = []
            for seed in b.SEEDS:
                run = runs[arm,seed][key]
                gaps, losses = [], []
                for scores,i in zip(run["scores"],target):
                    best = max(scores)
                    gaps.append(scores[i]-max(x for j,x in enumerate(scores) if j != i))
                    losses.append(best + log(fsum(exp(v-best) for v in scores)) - scores[i])
                rounded = [r["candidates"][j] if j is not None else ""
                           for r,j in zip(data[key],run["choice"]) if r["rounded"]]
                mass = [fsum(map(exp,row)) for row in run["scores"]]
                assert all(x <= 1.00001 for x in mass)
                stats.append([fsum(gaps)/len(gaps), fsum(losses)/len(losses), run["choice"].count(None),
                              run["matching"].count(None)//3, sum(s.endswith((":00",":30")) for s in rounded),
                              median(mass)])
            gap, loss, ties, joint, selected, probability = map(median,zip(*stats))
            body.append([key,arm,f"{gap:.3f}",f"{loss:.3f}",ties,joint,
                         f"{selected}/{len(rounded)}",f"{probability:.2%}"])
    table(["Panel","Arm","Margin","Loss","Rank ties","Joint ties","Round picks","Listed + stop"],body)


def patterns(data, runs):
    print("## What went wrong on a single question?\n")
    print("Descriptive breakdown of the same trials. Each display is queried for all three "
          "buses. Count displays where the independent rankings pick one time for all "
          "three, pick exactly two different times, or pick all three. The next column "
          "counts displays where all three picks coincide and joint assignment still "
          "gets all three right. The last three columns count turns won by each printed "
          "position. Exclude ties from the corresponding counts. Medians over seeds.\n")
    body = []
    for key in ("familiar","rewrite"):
        for arm in b.POLICIES:
            stats = []
            for seed in b.SEEDS:
                block = runs[arm,seed][key]
                choices = block["choice"]
                groups = [choices[i:i+3] for i in range(0,len(choices),3)]
                distinct = [len(set(g)) if None not in g else 0 for g in groups]
                recovered = sum(n == 1 and all(block["joint"][3*i:3*i+3]) for i,n in enumerate(distinct))
                stats.append([*(distinct.count(j) for j in (1,2,3)),recovered,
                              *(choices.count(j) for j in range(3))])
            body.append([key,arm,*map(median,zip(*stats))])
    table(["Panel","Arm","One /96","Two /96","Three /96","Recovered","First /288",
           "Middle /288","Last /288"],body)
    print("Free replies: count correct complete times, other listed times, times absent "
          "from the board, and all remaining replies. The final two columns are subsets "
          "of absent times, covering `:00` and `:30`. Each column is a separate median "
          "and the first four may not sum to 288.\n")
    body = []
    for key in ("familiar","rewrite"):
        for arm in b.POLICIES:
            stats = []
            for seed in b.SEEDS:
                replies = runs[arm,seed][key]["replies"]
                hit = sum(x["hit"] for x in replies)
                listed = sum(x["ended"] and x["text"].strip() in r["candidates"]
                             for r,x in zip(data[key],replies))
                absent = [x["text"].strip() for r,x in zip(data[key],replies)
                          if x["valid"] and ":" in x["text"] and x["text"].strip() not in r["candidates"]]
                stats.append([hit,listed-hit,len(absent),len(replies)-listed-len(absent),
                              *(sum(v.endswith(suffix) for v in absent) for suffix in (":00",":30"))])
            body.append([key,arm,*map(median,zip(*stats))])
    table(["Panel","Arm","Correct","Other listed","Absent","Other reply","Absent :00","Absent :30"],body)
    print("### Which answers changed?\n")
    print("Compare each edit with frozen on the exact same turns. ‘Already first’ counts "
          "newly correct free replies where the frozen model already ranked the right "
          "listed time above both alternatives. The final two columns count cases "
          "where the edit gained or lost both-correct status on a same-bus pair. "
          "Counts are pooled across five fits of the same questions. These are "
          "descriptive totals; decisions use paired medians and board-level resampling.\n")
    body = []
    for key in ("familiar","rewrite"):
        for arm in b.ARMS:
            stats = []
            for seed in b.SEEDS:
                old,new = (runs[name,seed][key] for name in ("frozen",arm))
                gains,losses = a.changes(old["greedy"],new["greedy"])
                prior = sum(r and not x and y for r,x,y in zip(old["rank"],old["greedy"],new["greedy"]))
                both = [[z["rank"][i] and z["rank"][i+3] for i in range(len(z["rank"])) if i%6<3]
                        for z in (old,new)]
                stats.append([gains,losses,prior,*a.changes(old["rank"],new["rank"]),*a.changes(*both)])
            body.append([key,arm,*map(sum,zip(*stats))])
    table(["Panel","Arm","Greedy gains","Greedy losses","Already first","Rank gains","Rank losses",
           "Rank pairs gained","Rank pairs lost"],body)


def validate(folder, data, runs):
    print("## Validation\n")
    check = a.unpadded(folder, data)
    base = runs["frozen",b.SEEDS[0]]
    print("All five zero controls match the standalone baseline exactly. A second calculation "
          "uses straight tokenization of the chat text, no padding, no edit hooks and "
          "cross entropy from the output head. The primary grades stay fixed. "
          "Changes below count individual decisions on complete candidate strings. "
          "The last column gives the largest absolute change in a complete log score "
          "on that panel, before either decision rule.\n")
    body = []
    for key in ("train", *b.CORE):
        for method in ("rank","joint"):
            new, old = check[key],base[key]
            choice = "choice" if method == "rank" else "matching"
            worst = max(abs(v-w) for x,y in zip(old["scores"],new["scores"]) for v,w in zip(x,y))
            body.append([key,method,len(old[method]),sum(x!=y for x,y in zip(old[choice],new[choice])),
                         sum(old[method]),sum(new[method]),total(base,method,key),total(check,method,key),
                         f"{worst:.6g}"])
    table(["Panel","Method","Turns","Different","Hits","Check hits","Both","Check both",
           "Max log score change"],body)
    print("A first- or last-position rule gets exactly 96/288 turns and zero changed pairs "
          "on each wording. Assigning the first time to the first question, the second to "
          "the second and the third to the third gets 103/288 and zero changed pairs. "
          "The literal parser in [the tests](test_selection.py) checks all 1,200 references.\n")
    print("Each fit replays all step and coefficient hashes. The shuffled control retains "
          "some true answers by chance. For each seed, independently reconstruct the first "
          "24 objective values (six queries × four arms) from the unedited audit scores "
          "and compare the physical update norms with 0.6. Report maximum absolute errors.\n")
    body = []
    for seed in b.SEEDS:
        fit = f.read(folder/f"fit-{seed}.jsonl")
        accidental = sum(x==y for step in b.plan(seed,data["train"])
                         for x,y in zip(step["target"],step["shuffle"]))
        body.append([seed,accidental,f"{a.check_first_step(fit,check):.3g}",
                     f"{max(abs(x-.6) for x in fit['norms']):.3g}"])
    table(["Seed","Shuffled matches /192","Initial objective error","Weight norm error"],body,last=True)


def render(folder=a.RECORDS):
    data, runs = a.load(folder)
    print("# Evidence selection: full results\n")
    print("Generated from [sealed records](records/records.sha256). [Design](PROTOCOL.md) · "
          "[Reproduce](REPRODUCE.md). Rank scores one query against three complete times. "
          "Joint matches one time to each of three queries for the current display alone. "
          "Greedy scores the actual generated reply.\n")
    primary(runs)
    for name in ("train","familiar","rewrite"):
        selections(runs,name)
    wording(runs)
    order(runs)
    monitors(data, runs)
    detail(data,runs)
    patterns(data,runs)
    validate(folder,data,runs)


if __name__ == "__main__":
    render(Path(sys.argv[1]) if len(sys.argv)>1 else a.RECORDS)
