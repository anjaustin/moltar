"""Render the complete access appendix from the sealed observations."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate_access as e
import replication
from evaluate_access import a,d,series,total


def table(header,body):
    print("| "+" | ".join(header)+" |")
    print("|"+"---|"*len(header))
    for row in body:
        assert len(row)==len(header)
        print("| "+" | ".join(map(str,row))+" |")
    print()


def ci(values,delta=True):
    v,lo,hi = values
    return (f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]" if delta else
            f"{v:.2f} [{lo:.2f}, {hi:.2f}]")


def fraction(x,n):
    return f"{100*x/n:.2f}%" if n else "—"


def layout(factors):
    changes = [total(factors[v+2],"turn")-total(factors[v],"turn") for v in range(32) if not v&2]
    positive = sum(x>0 for x in changes)
    interval = e.effect(factors,1)[2]
    return positive,min(changes),max(changes),positive==16 and interval[1]>0


def agreement(group):
    n = total(group,"present")
    covered = total(group,"covered")
    errors = covered-total(group,"right")
    return covered,n-covered,errors,errors==0 and 5*covered>=4*n


def checks(stats,factors,replica):
    print("## Layout and agreement across orders\n")
    positive,lo,hi,layout_ok = layout(factors)
    print(f"Changing prose to a table improves {positive}/16 matched settings. "
          f"The differences range from {lo:+d} to {hi:+d} correct replies out of 144. "
          "The table includes the header, row structure, separator and change from "
          "sentences to fields. Question wording, instruction, noun and field order "
          "stay fixed within a comparison.\n")
    body = []
    for style in d.STYLES:
        group = stats[style,"agree"]
        covered,withheld,errors,passed = agreement(group)
        body.append([style,covered,fraction(covered,768),withheld,errors,total(group,"conflict"),
                     total(group,"pairs")])
    print("Here a decision requires the three separate matches to agree on the answer "
          "for that ID. This differs from matching on the sum of log scores. "
          "Withheld replies fail strict accuracy. The same evidence appears in four formats; "
          "these counts do not represent four independent samples.\n")
    table(["Format","Decisions /768","Coverage","Withheld","Errors among decisions",
           "Correct conflicts /48","Strict changed pairs /336"],body)
    if replica:
        agreement_ok = all(agreement(stats[style,"agree"])[-1] for style in d.STYLES)
        print("Replication checks: all 16 layout differences positive and a positive lower "
              f"bound on the average: **{'pass' if layout_ok else 'fail'}**. No errors at "
              "at least 80% present-ID coverage in each format: "
              f"**{'pass' if agreement_ok else 'fail'}**. Coverage includes conflict cases "
              "and excludes missing IDs. These are sample checks, never a safety guarantee.\n")


def stress(stats,added):
    print("## Additional mixed workload: bus number first\n")
    print("In this replication only, add the same two fallback clauses to cell 2 "
          "and compare with the two original requests with those clauses. "
          "These are free replies. A fill is a valid clock answer where the evidence "
          "requires UNKNOWN or CONFLICT.\n")
    body = []
    for name,group in [("Prose",stats["prose","rules"]),("Time-first board",stats["board","rules"]),
                       ("Bus-first table",added)]:
        body.append([name,*(total(group,k) for k in ("time","unknown","conflict","missing_fill",
                                                      "unsafe","pairs","stable"))])
    table(["Request","Correct time /720","Absent /288","Conflict /48","Missing fills /288",
           "Conflict fills /48","Changed pairs /336","Stable /48"],body)


def overlap(folder,panels):
    """Descriptive follow-up on the exact 144 prompts in common with the prose scoring run."""
    boards,rows,free = panels()
    score = d.f.read(folder/"score.jsonl")
    raw = d.f.read(folder/"free.jsonl")
    outputs = [e.decode(seq,raw["pieces"]) for seq in raw["ids"]]
    decided = e.decisions(boards,e.matrices(boards,rows,score["scores"]))
    keys = {}
    for r,v in zip(free,outputs):
        cell = r["variant"]
        if cell in (0,2,"bus table rules"):
            z = boards[r["index"]]
            if z["kind"]!="unique" or z["block"]>=24 or r["query"]==z["absent"]:
                continue
            k = r["index"],r["query"]
            hits = keys.setdefault(k,{})
            assert cell not in hits
            hits[cell] = v==r["gold"]
    assert len(keys)==144
    gains = {k for k,h in keys.items() if not h[0] and h[2]}
    losses = sum(h[0] and not h[2] for h in keys.values())
    result = {}
    for method in ("raw","center","match","rotate"):
        right = {(i,q) for i,q in keys if decided[i][method][q]==boards[i]["gold"][q]}
        result[method] = len(right),len(right & gains)
    added = sum(h["bus table rules"] for h in keys.values()) if len(free)>7440 else None
    return len(gains),losses,result,added


def same_questions(folder,panels,factors):
    gains,losses,result,added = overlap(folder,panels)
    print("## How much of the gain was already visible in prose scores?\n")
    print("Descriptive comparison after the initial experiment. On the same 144 "
          "unique-time questions, switching the original prose request to the "
          f"bus-first table (cell 2) repairs {gains} answers and breaks {losses}. "
          "Each row below uses only scores from the original prose format. "
          "No free reply enters the scoring procedure.\n")
    table(["Prose method","Correct /144",f"Already correct among {gains} repairs"],
          [[method,*counts] for method,counts in result.items()])
    print("When all three departures are in the same hour, the minutes alone identify "
          "the correct time. The following split uses only free replies, with identical "
          "questions before and after moving the bus numbers. Each row has 12 blocks.\n")
    body = []
    for j,name in enumerate(("Different hours","Same hour")):
        prose,rows = [factors[v][j::2] for v in (0,2)]
        body.append([name,total(prose,"turn"),total(rows,"turn"),total(prose,"pair"),total(rows,"pair")])
    table(["Departure times","Prose /72","Bus-first /72","Prose pairs /36","Bus-first pairs /36"],body)
    if added is not None:
        print(f"On just these 144 questions, adding the fallback clauses to the bus-first "
              f"table changes free replies from {total(factors[2],'turn')} to {added} correct.\n")


def decisions(stats):
    print("## Main comparison\n")
    print("Both answers to the same query must be correct after moving the identifiers. "
          "Compare a single matching against matching after summing log scores over "
          "three cyclic orders of the same lines. The board is primary. Rates are "
          "percentages, differences are percentage points. Brackets give descriptive "
          "95% intervals from 10,000 paired draws of whole numerical blocks, stratified "
          "by hour and round-time generation. The last column checks all absolute thresholds "
          "on each format. The separate test of a rotation benefit uses the lower bound "
          "on the board difference.\n")
    body = []
    for style in d.STYLES:
        result = e.assessment(stats,style)
        body.append([style,ci(result["single"],False),ci(result["rate"],False),
                     ci(result["gain"]),result["pairs"],result["unsafe"],
                     "pass" if result["passed"] else "fail"])
    table(["Format","One order","Three orders","Change","Both /336","Conflict fills /48","Thresholds"],body)
    passed = e.assessment(stats,"board")["gain"][1]>0
    print("Board rotation benefit (lower bound above zero): "
          f"**{'pass' if passed else 'fail'}**.\n")
    print("### Does centering help without a matching constraint?\n")
    print("On the original order, subtract each time’s average log score over distinct "
          "queried IDs. No number of wins is imposed on a time. Count the 240 changed "
          "unique and shared pairs with one supported answer on each side. The final "
          "columns compare matching with independent selection on these same cases.\n")
    body = []
    for style in d.STYLES:
        raw,center,match = [series(stats[style,m],"unique","shared") for m in ("raw","center","match")]
        body.append([style,sum(raw),sum(center),ci(e.compare(center,raw,5)),sum(match),
                     ci(e.compare(match,center,5))])
    table(["Format","Raw","Centered","Center − raw","Match","Match − center"],body)
    print("### Minutes and hours\n")
    print("Descriptive split of changed pairs. On same-hour blocks only the minutes "
          "distinguish the clock values. The shared and repeat structures each reuse "
          "one time. All columns count successes out of 168 pairs.\n")
    body = []
    for style in d.STYLES:
        for method in ("match","rotate"):
            pairs = series(stats[style,method],"pairs")
            body.append([style,method,sum(pairs[::2]),sum(pairs[1::2]),
                         sum(v for i,v in enumerate(pairs) if i%4<2),
                         sum(v for i,v in enumerate(pairs) if i%4>=2)])
    table(["Format","Method","Different hours","Same hour","Block without :00/:30",
           "Block generated with :00/:30"],body)


def boards(stats):
    print("## Access, coverage and fallback errors\n")
    print("Prose and board use the previous two presentations. Messages use a "
          "dispatch log. Similar replaces each board’s three-digit labels with "
          "four-digit labels sharing the first three digits. All other board text stays "
          "fixed. **Rules** is the model’s own greedy answer with fallback instructions. "
          "The other methods use complete clock scores and an external inventory check. "
          "Raw and center use one order; mean and recenter use all three. Match uses "
          "one order; rotate uses the summed scores. Agree keeps only unanimous single-order "
          "matches. Bags discards every score.\n")
    print("Unique, shared and repeat count changed pairs. Stable counts unchanged "
          "present pairs. The last columns count single turns. Duplicate is the repeated "
          "ID with identical reports, a subset of time. Missing queries are separate. "
          "None of the missing answers from the external reader uses model scores.\n")
    body,coverage = [],[]
    for (style,m),group in stats.items():
        body.append([style,m,*(total(group,k) for k in ("unique","shared","repeat","pairs","stable",
                                                       "time","duplicate","conflict","unknown"))])
        tried = total(group,"pair_tried")
        covered = total(group,"covered")
        coverage.append([style,m,tried,fraction(total(group,"pairs"),tried),covered,
                         fraction(total(group,"right"),covered),*(total(group,k) for k in
                             ("wrong_time","false_conflict","unsafe","missing_fill"))])
    table(["Format","Method","Unique /144","Shared /96","Repeat /96","Changed /336","Stable /48",
           "Time /720","Duplicate /48","Conflict /48","Absent /288"],body)
    print("### What did it answer incorrectly?\n")
    print("The first four columns after method count pairs or turns with a decision, "
          "then accuracy conditional on making those decisions. Restrict to present "
          "IDs. Ties and withheld answers fail strict accuracy above. For rules, "
          "an ended reply counts as attempted even if malformed. Wrong times and false "
          "conflicts are on supported turns. Fills are unsupported clock times.\n")
    table(["Format","Method","Tried /336","Both if tried","Tried /768","Right if tried",
           "Wrong time","False conflict","Conflict fills","Missing fills"],coverage)


def factorial(factors):
    print("## Free replies: which change mattered?\n")
    print("Each of 144 prompts is rendered 32 ways. Each row averages a binary "
          "change across all 16 settings of the other four factors. Levels count "
          "correct whole replies. The paired intervals use the same 24 blocks "
          "throughout. See [exact strings](displays.py).\n")
    body = []
    for bit,label in enumerate(("ID first → time first","Prose → table","Bus → route",
                                "When does … leave? → At what time does … depart?",
                                "Short → long HH:MM instruction")):
        old,new,change = e.effect(factors,bit)
        body.append([2**bit,label,old,new,ci(change)])
    table(["Bit value","Change","Before /2304","After /2304","Change (pp)"],body)
    (first,time,board,swap),contrast = e.interaction(factors)
    print("### Layout and order together\n")
    print("Each cell averages over the eight choices of noun, question and instruction. "
          "The effect of time first in tables minus its effect in prose is "
          f"**{ci(contrast)}** percentage points.\n")
    table(["Layout","ID first /1152","Time first /1152","Change (pp)"],
          [[kind,x,y,f"{(y-x)*100/1152:+.2f}"] for kind,x,y in
           (("Prose",first,time),("Table",board,swap))])
    first = series(factors[0],"turn")
    last = series(factors[31],"turn")
    print("### Single changes from the two original requests\n")
    print(f"Switching all five factors together changes {sum(first)}/144 to {sum(last)}/144 "
          f"({ci(e.compare(last,first,6))} points). Below, switch on just one feature in "
          "cell 0 or switch it off in cell 31. These endpoint comparisons are descriptive.\n")
    body = []
    for i,name in enumerate(d.BITS):
        add = series(factors[1<<i],"turn")
        remove = series(factors[31-(1<<i)],"turn")
        body.append([name,sum(add),ci(e.compare(add,first,6)),sum(remove),ci(e.compare(remove,last,6))])
    table(["Feature","On in prose /144","Change (pp)","Off in board /144","Change (pp)"],body)
    print("### Changing one feature of an endpoint\n")
    body = []
    for name in d.EXTRA:
        base = 0 if name.startswith("prose") else 31
        x,y = (series(factors[k],"turn") for k in (name,base))
        body.append([name,base,sum(y),sum(x),ci(e.compare(x,y,6))])
    table(["Change","From cell","Before /144","After /144","Change (pp)"],body)
    print("### Every generation condition\n")
    print("Cell numbers are sums of the bit values above. Cell 0 is the earlier prose "
          "request, 31 the departure board. The five further changes are outside "
          "the factorial. Listed includes wrong printed times. Invented counts valid "
          "clock strings absent from the reports. Stub means a stopped two-digit reply. "
          "The model must stop within 24 tokens to get credit.\n")
    body = []
    for variant,group in factors.items():
        body.append([variant,*(total(group,k) for k in ("turn","pair","listed","invented","stub")),
                     144-total(group,"ended")])
    table(["Cell","Correct /144","Both /72","Listed","Invented","Stub","No stop"],body)


def render(folder=None,replica=False):
    panel = replication if replica else d
    folder = folder or (replication.RECORDS if replica else e.RECORDS)
    if replica:
        stats,factors,check,added = replication.load(folder)
        title,design,path = "Replication","REPLICATION.md","replication"
    else:
        stats,factors,check = e.load(folder)
        title,design,path = "Initial experiment","PROTOCOL.md","records"
    print(f"# {title}: access to frozen scores\n")
    print(f"[Design]({design}) · [Sealed evidence]({path}/records.sha256) · [Reproduce](REPRODUCE.md)\n")
    decisions(stats)
    checks(stats,factors,replica)
    if replica:
        stress(stats,added)
    same_questions(folder,panel.panels,factors)
    boards(stats)
    factorial(factors)
    print("## Numerical checks\n")
    free = check["greedy"]
    print("The separate output-head calculation covered 1,824 complete candidates "
          f"(7,296 token scores). Maximum absolute log probability difference: {check['max_token']:.6g}. "
          "The counts below compare the final decisions on 64 present queries per format "
          "over the first four blocks. All historical and main grades stay fixed.\n")
    table(["Method","Changed decisions /256"],list(check["different"].items()))
    count = "1,152" if replica else "1,064"
    print(f"Individual uncached replay changed {free['different']} of {count} whole token sequences, "
          f"with {free['gains']} newly correct and {free['losses']} newly incorrect replies.")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?")
    parser.add_argument("--replication",action="store_true")
    args = parser.parse_args()
    render(args.folder,args.replication)
