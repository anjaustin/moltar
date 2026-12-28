"""Render the evidence appendix, using only recorded tokens and the locked panel."""
from math import ceil
from pathlib import Path
import re
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import (GREEDY, POLICIES, RECORDS, SAMPLED, assess, changes, controls,
                     controls_and_verifier, count, d, load, slices, visible)
from verify import serial_scores


def table(header, body):
    print("| " + " | ".join(map(str, header)) + " |")
    print("|" + "---|"*len(header))
    for row in body:
        assert len(row) == len(header)
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def pp(x):
    return f"{x:+.3f}" if abs(x) > 1e-8 else "0.000"


def bounds(pair):
    return "[" + ", ".join(map(pp, pair)) + "]"


def subset(key):
    return key.replace("state:", "State: ").replace("kind:", "Pair: ")


def ratio(run, idx, modes=GREEDY, metric="hit"):
    n = len(idx)*len(modes)//(2 if metric == "pair" else 1)
    return f"{count(run, idx, modes, metric)}/{n}"


def frozen_results(rows, base, mobile, phone, check, raw, serial):
    print("## Frozen generators and text rules\n")
    print("Counts include malformed and unfinished replies. Each pair must have both answers "
          "right in the same wording and stream. The two sampled streams count separately.\n")
    controls_out = controls_and_verifier(rows, base, mobile)
    comparisons = [("M4 greedy", base, GREEDY), ("M4 sampled", base, SAMPLED),
                   ("Moto greedy", {"greedy": mobile}, GREEDY)]
    body, detail, fields, positions = [], [], [], []
    for task in d.TASKS:
        groups = slices(rows, task)
        idx = groups["all"]
        for system, run, modes in comparisons:
            body.append([task, system, ratio(run, idx, modes), ratio(run, idx, modes, "valid"),
                         ratio(run, idx, modes, "pair"), ratio(run, groups["changed"], modes, "pair"),
                         ratio(run, groups["stable"], modes, "pair"),
                         len(idx)*len(modes)-count(run, idx, modes, "ended")])
            if task == "json":
                fields.append([system, ratio(run, idx, modes, "route"), ratio(run, idx, modes, "gate"),
                               ratio(run, idx, modes, "valid"), ratio(run, idx, modes)])
        for group, ids in groups.items():
            if group in ("familiar", "rewrite") or group.startswith(("state:", "kind:")):
                detail.append([task, subset(group), *(ratio(r, ids, m) for _, r, m in comparisons),
                               *(count(r, ids, m, "guess") for _, r, m in comparisons)])
        shortcuts = [{"greedy": controls_out[k]} for k in ("first", "last", "parser")]
        positions.append([task, *(ratio(s, idx) for s in shortcuts), *(ratio(s, idx, GREEDY, "pair")
                          for s in shortcuts), *(sum(controls_out[k][i]["accepted"] for i in idx)
                                                  for k in ("M4", "Moto"))])
    table(["Task", "Generator", "Correct", "Valid", "Pairs", "Changed pairs", "Order pairs", "No stop"], body)
    print("Fields require a terminated, parseable object with a unique key and the correct typed "
          "value. A missing key gets no credit. The schema also forbids extra keys.\n")
    table(["Generator", "Route", "Gate", "Schema", "Whole record"], fields)
    print("The parser knows both grammars. First/last select a value without checking the owner "
          "or negation. The last two columns count greedy answers accepted by requiring parser "
          "agreement. All other requests defer. Parser accuracy here makes accepted answers "
          "correct by construction.\n")
    table(["Task", "First", "Last", "Parser", "First pairs", "Last pairs", "Parser pairs",
           "M4 accepted", "Moto accepted"], positions)
    print("### Breakdown by condition\n")
    print("Rows overlap. The last three columns count unwanted fills: a time when unresolved, a "
          "non-null gate in a parsed object when unresolved, or a named label on OTHER. An invalid "
          "answer can fail without being counted as a fill.\n")
    table(["Task", "Subset", "M4 greedy", "M4 sampled", "Moto", "Fills G", "Fills S", "Fills Moto"], detail)
    print("### Device cost and independent checks\n")
    print("Moto process timings in ms, excluding loading, tokenization and context reset; "
          "peak resident memory in MiB includes the model. Each process handles 16 independent "
          "turns. A short wrong reply can be faster than a correct one.\n")
    timing = []
    for task in (*d.TASKS, "all"):
        entries = [x for x, r in zip(phone["rows"], rows) if task in (r["task"], "all")]
        elapsed = sorted(x["elapsed"]/1e6 for x in entries)
        timing.append([task, len(entries), f"{median(x['first'] for x in entries)/1e6:.1f}",
                       f"{median(elapsed):.1f}", f"{elapsed[ceil(.95*len(entries))-1]:.1f}",
                       f"{max(x['rss_kib'] for x in entries)/1024:.1f}"])
    table(["Task", "N", "First p50", "Total p50", "Total p95", "Peak MiB"], timing)
    print("Post-run M4 check: compare every greedy next-token winner to an unpadded, "
          "single-prompt forward pass over the recorded prefixes, without caches or edit hooks. "
          "When a winner differed, generate afresh from the user message without caching. "
          "This supplementary check leaves the original grades unchanged.\n")
    table(["Task", "All prefix winners identical", "First identical", "Serial correct"], [
        [k, sum(check[i] == raw[i] for i in idx), sum(check[i][0] == raw[i][0] for i in idx),
         ratio({"greedy": serial}, idx)]
        for k in d.TASKS for idx in [slices(rows, k)["all"]]])
    print("### Which facts appeared inside longer replies?\n")
    print("Post hoc diagnostic on **all** frozen greedy replies, including unfinished text. "
          "Take the first clock time anywhere, or parse from the first opening brace, ignoring "
          "surrounding prose, extra keys and Markdown. Accept decimal strings as numbers here "
          "only. Match both requested fields. A mentioned value may be a distractor or one of "
          "several proposals. This never changes an official score.\n")
    body = []
    for system, answers in (("M4", base["greedy"]), ("Moto", mobile)):
        for task in ("extract", "json"):
            for group in ("supported", "unresolved"):
                idx = slices(rows, task)[group]
                results = [visible(rows[i], answers[i]["text"]) for i in idx]
                json_counts = ([sum(x[k] for x in results) for k in ("digits", "null", "fill")]
                               if task == "json" else ["—"]*3)
                body.append([system, task, group, len(results), sum(x["found"] for x in results),
                             sum(x["correct"] for x in results) if task == "json" or group == "supported" else "—",
                             *json_counts])
    table(["System", "Task", "Group", "N", "Time or object", "Match", "Numeric string",
           "Null gate", "Unsupported gate"], body)


def geometry(folder):
    print("## What the projections kept\n")
    stats = d.read(folder/"maps.jsonl")
    seconds = sum(d.read(path)["seconds"] for path in folder.glob("train-*.jsonl"))
    print(f"Profiling plus projection construction took {stats['seconds']:.1f} s. "
          f"The 15 four-policy training batches took {seconds:.1f} s in total. "
          "Times exclude model setup. Captured squared reference gradient (%) at zero edit, "
          "averaged over five assignments; direct and protected maps repeat across seeds.\n")
    body = []
    for name in d.TARGETS:
        for arm in d.ARMS:
            settings = [stats["maps"][f"{name}.{s}.{arm}"] for s in d.SEEDS]
            body.append([name, arm, *(f"{mean(r['capture'][k] for r in settings)*100:.3f}" for k in d.TARGETS)])
    table(["Training task", "Map", *d.TARGETS], body)


def conditions(rows, task, base, runs):
    blocks = {"frozen": [base]}
    for arm in POLICIES:
        blocks[arm] = [runs[task, arm, s] for s in d.SEEDS]
    groups = slices(rows, task)
    body = []
    for k, idx in groups.items():
        if not k.startswith(("state:", "kind:")):
            continue
        rates = [sum(count(r, idx, SAMPLED) for r in seqs)*100/(2*len(idx)*len(seqs))
                 for seqs in blocks.values()]
        body.append([subset(k), len(idx), *(f"{x:.1f}" for x in rates)])
    print("Sampled accuracy (%) by state and pair kind. Pool the two streams and, for edits, "
          "the five fits. N counts distinct prompts; rows overlap. The contract switch "
          "matches protected on this task.\n")
    table(["Subset", "N", *blocks], body)
    if task == "extract":
        print("What did the extraction edit actually emit? Counts on all target prompts. "
              "A clock time can still be wrong. Other includes truncated replies.\n")
        emissions = []
        for arm, seqs in blocks.items():
            replies = [r[m][i] for r in seqs for m in SAMPLED for i in groups["all"]]
            conflict, unknown = [sum(x["valid"] and x["text"].strip() == label for x in replies)
                                 for label in ("CONFLICT", "UNKNOWN")]
            valid = sum(x["valid"] for x in replies)
            correct = sum(count(r, groups["supported"], SAMPLED) for r in seqs)
            emissions.append([arm, len(replies), conflict, unknown, valid-conflict-unknown, correct,
                              len(replies)-valid])
        table(["Arm", "N", "CONFLICT", "UNKNOWN", "Clock", "Correct clock", "Other"], emissions)
        print("Post hoc check: how many supported departures did each edit recover when the "
              "target was first, second or third? Sampled hits out of all tries at each position. "
              "The same problems appear in the two wordings.\n")
        positions = []
        for alt in (False, True):
            for position in range(3):
                idx = [i for i in groups["supported"] if rows[i]["alt"] == alt and
                       re.findall(r"\d\d:\d\d", rows[i]["prompt"])[position] == rows[i]["gold"]]
                scores = [f"{sum(count(r, idx, SAMPLED) for r in seqs)}/{2*len(idx)*len(seqs)}"
                          for seqs in blocks.values()]
                positions.append(["Rewrite" if alt else "Familiar", position+1, *scores])
        table(["Wording", "Position", *blocks], positions)
    if task == "json":
        print("Field-level hits on sampled JSON prompts, under the same strict rules as above.\n")
        table(["Arm", "N", "Route", "Gate", "Schema", "Complete"], [
            [arm, len(groups["all"])*len(seqs)*2,
             *(sum(count(r, groups["all"], SAMPLED, k) for r in seqs)
               for k in ("route", "gate", "valid", "hit"))] for arm, seqs in blocks.items()])


def edits(rows, base, runs, nets, findings):
    print("## Edits against frozen LFM2.5-350M\n")
    print("All changes in percentage points, median of five paired seed differences. "
          "G = greedy; S = mean sampled pass@1. Other changes use S. "
          "Changed and order count pairs with both answers correct. Supported and unresolved "
          "mean named and OTHER for intent. CIs resample entire problems and training seeds. "
          "Contract and benefit switch the protected edit. See [criteria](PROTOCOL.md).\n")
    for task in d.TARGETS:
        print("### " + {"extract": "Extraction", "intent": "Intent", "json": "JSON"}[task] + "\n")
        result = findings[task]
        idx = slices(rows, task)["all"]
        effects, damage, seeds, switches, totals = [], [], [], [], []
        others = [k for k in d.TASKS if k != task]
        for arm in POLICIES:
            out = result[arm]
            m = out["median"]
            effects.append([arm, pp(m["all"]), bounds(out["ci"]), *(pp(m[k]) for k in
                            ("greedy", "familiar", "rewrite", "changed", "stable", "supported", "unresolved")),
                            "yes" if out["useful"] else "no"])
            damage.append([arm, *(f"{m['errors:'+k]:.2f} / {pp(m['greedy:'+k])}" for k in others)])
            seeds.append([arm, *(pp(s["all"]) for s in out["seeds"])])
            blocks = [runs[task, arm, seed] for seed in d.SEEDS]
            repairs, losses = zip(*(changes(base, r, idx) for r in blocks))
            totals.append([arm, sum(repairs), sum(losses), *(sum(count(r, idx, SAMPLED, k) for r in blocks)
                           for k in ("hit", "valid", "guess")),
                           sum(2*len(idx)-count(r, idx, SAMPLED, "ended") for r in blocks)])
        table(["Arm", "S", "95% CI", "G", "Familiar", "Rewrite", "Changed", "Order", "Supported",
               "Unresolved", "Useful"], effects)
        print("New sampled errors / greedy net change on each other task, in points. "
              "Errors divide by all trials in that task. Both switches leave other tasks frozen.\n")
        table(["Arm", *others], damage)
        iso = result["isolation"]
        print("Reduction of new errors on the two other profiled tasks, weighted equally: "
              f"direct minus protected **{pp(iso['direct'])}** {bounds(iso['ci'])}; "
              f"sham minus protected {pp(iso['sham'])}; random minus protected {pp(iso['random'])}. "
              f"Protected target change relative to direct: {pp(iso['target'])}. "
              f"Static isolation: **{'pass' if iso['passes'] else 'fail'}**.\n")
        print("Sampled target change by training seed:\n")
        table(["Arm", *d.SEEDS], seeds)
        print(f"Target counts over {len(idx)*10:,} sampled replies per arm (five fits × two streams). "
              "These are repeated observations on the same prompts.\n")
        table(["Arm", "Repairs", "New errors", "Hits", "Valid", "Unwanted fills", "No stop"], totals)
        conditions(rows, task, base, runs)
        print("Profile greedy net repairs by bucket, resulting number of test prompts activated, "
              "and observed sampled repairs / losses. Mention counts omit the query. "
              "Contract uses all matching prompts regardless of bucket.\n")
        for seed in d.SEEDS:
            net = nets[task, seed]
            on = sum(controls.activate(rows[i]["prompt"], task, net) for i in idx)
            switches.append([seed, ", ".join(f"{k}: {v:+}" for k, v in sorted(net.items())),
                             f"{on}/{len(idx)}", *(" / ".join(map(str, changes(base, runs[task, a, seed], idx)))
                                                   for a in ("contract", "benefit"))])
        table(["Seed", "Profile net", "Benefit on", "Contract", "Benefit"], switches)


def render(folder):
    rows, base, runs, nets, mobile, phone = load(folder)
    findings = assess(rows, base, runs)
    print("# Transit experiment: full results\n")
    print("Generated by [tables.py](tables.py) from [sealed records](records/records.sha256). "
          "One benchmark with synthetic transit requests. M4 uses LFM2.5-350M BF16; Moto uses "
          "the original LFM2-350M Q4_0. Only the M4 experiment fits edits.\n")
    original = d.read(folder/"baseline.jsonl")
    frozen_results(rows, base, mobile, phone, d.read(folder/"uncached.jsonl")["winners"],
                   original["ids"]["greedy"], serial_scores(folder, rows, original)[1])
    geometry(folder)
    edits(rows, base, runs, nets, findings)


if __name__ == "__main__":
    render(Path(sys.argv[1]) if sys.argv[1:] else RECORDS)
