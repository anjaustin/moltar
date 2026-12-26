"""Load and validate the market study without modifying any source notes."""
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit
import csv
import re

from review import apply, REVIEW, RESOLVE, EXTEND, PRIVACY, INVENTORY, COMPLETE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = "Moltar market opportunities"
OUT = ROOT / "reports" / NAME
DATE = "20 December 2026"
GROUPS = {**{letter:"Workflow · "+letter for letter in "ABCDEFGHIJ"},
          "T":"Technical", "V":"Value", "X":"Multipliers", "Y":"Deployment", "Z":"Review"}
FIELDS = "id sector application buyer baseline source_data advantage lever path metric target reject fit refs".split()
ROUTE = {
    "Search": "A person reads approved local text and verifies the original. Ranking suggests candidates; it cannot certify completeness, eligibility or live state.",
    "Resolve": "Separate typed prototype. Requires a confirmed key, exact unit, complete authorized snapshot, trusted digest and explicit corrections. Integration and import remain open.",
    "Extend": "Additional software and validation required: for example, joins, complete scans, version comparisons or a form rule."
}
LEGEND = [
    ("Purpose", "Decision guide", "Compare a proposed lookup with the strongest usable alternative. Buyer roles, access, savings and willingness to pay are hypotheses. A source supports only the point listed beside it."),
    ("Read", "Applications", "Filter by sector, review status, path, lever or workflow evidence. Read each row across for the proposed buyer, strongest controls to test, inputs, reason to try, measurement and reasons to stop."),
    ("Read", "Shortlist", "The original nominations after independent challenge, including removals. The remaining catalog had a title and metric screen with targeted checks. The same IDs recur across sheets."),
    ("Read", "Deployment", "A representative example for each sector. Verify host, rights, access, revision and the equipment that can actually leave the kit."),
    ("Read", "Sources", "Look up the comma-separated keys. Click a source title to open the publisher’s page. Shared URLs can support different statements. Web access is needed only to follow external links."),
    ("Review", "Experiment", "Supervised replay after clearance. Test in order: M001, M090, M175. No pilot has run."),
    ("Review", "Partner", "Discuss only with a workflow owner who can authorize records and demonstrate a residual problem."),
    ("Review", "Removed", "Removed from the shortlist. Keep as a comparison or failure case; reopen only if the proposed control fails."),
    ("Review", "Catalog", "Other proposal. No shortlist decision or individual commercial validation."),
    ("Workflow", "Direct", "A source documents the underlying task. This grade says nothing about product readiness, adoption, buyer demand or gains."),
    ("Workflow", "Adjacent", "A source covers related records or activity. Confirm the proposed step with the operator before testing."),
    *[("Path", k, v) for k,v in ROUTE.items()],
    ("Lever", "Evidence", "Test whether different wording or scattered evidence makes the applicable passage hard to find."),
    ("Lever", "Offline", "Confirm the remaining blocked time after the incumbent’s cache and ordinary fallback. Separate drills from natural outages."),
    ("Lever", "Versions", "Confirm entity, scope, edition, correction links and cutoff before ranking. Reject any wrong-version shortcut."),
    ("Lever", "Privacy", PRIVACY),
    ("Lever", "Footprint", "Match coverage on the same device. Measure the whole installation and peak update space separately. Charge for any retained viewer."),
    ("Measurement", "10× proposed", "User-requested screening hurdle on each row’s named measure. All gains are unproven. Use positive, comparable baselines and the same statistic, scope, horizon, unit, case mix and service quality."),
    ("Measurement", "Accepted work", "Track all attempts, preparation, updates, checking, retries, failures and fallback per independently accepted outcome. Also report success by deadline on all arrivals. A referral counts only when contracted."),
    ("Measurement", "Time and cost", "Track elapsed and paid time separately, including all failures. A step ratio cannot establish a whole-job gain, price or ROI. Compare qualified controls at equal quality. Report zeros as absolute outcomes."),
    ("Measurement", "Safety veto", "Stop on critical wrong assertions, unauthorized disclosure or failed withdrawal. A reviewer checks originals, missing evidence and conflicts. Leave decisions and transactions to the responsible operator."),
    ("Measurement", "Controls", "Compare the configured incumbent and low-cost local alternatives. Baseline cells include proposed test controls; consult Sources for the documented features. A cheaper equivalent within the buyer’s materiality margin wins."),
    ("Access", "Before a trial", "Obtain written Moltar permission for commercial work, including for-profit R&D. Review both model licenses, runtime notices and rights to export, index, cache, show and withdraw content for each role."),
    ("Access", "Data handling", "Use cleared or synthetic material, a dated manifest with page or row links and manual scoping. No automatic OCR, translation, connectors, live updates, user isolation or domain authorization assumed."),
    ("Access", "Sensitive cases", "Use public instructions and invented cases for health administration. Exclude personal, privileged and payment records. No clinical, legal, payroll, eligibility, warranty or regulatory determinations."),
    ("Scope", "Source keys", "A–J: sector records. T: technology. V: value and alternatives. X: comparator measurements. Y: deployment. Z: independent challenge. See the linked source’s original region, edition and conditions before use."),
    ("Scope", "Shared tests", "Related IDs can share a benchmark design. Keep the asset, period, role, release and decision labels distinct. Overlapping jobs cannot be added as independent markets."),
    ("Edition", DATE, "Static research catalog. Source: sector and deployment registers, independent challenge and measurement notes. Research credit: T. Josserand-Austin and Moltar contributors (2026). No calculator inputs on these sheets."),
]

def read(file, fields):
    with (HERE/file).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE)
        assert reader.fieldnames == fields, (file,reader.fieldnames)
        for row in reader:
            assert None not in row and all((v or "").strip() for v in row.values()), (file,row)
            yield {k:v.strip() for k,v in row.items()}

def keys(r):
    return r["refs"].split(",")

def tally(a, field):
    return dict(Counter(r[field] for r in a))

def load():
    raw=[r for l in "ABCDEFGHIJ" for r in read(l+".psv", FIELDS)]
    assert [r["id"] for r in raw] == [f"M{i:03d}" for i in range(1,286)]
    assert tally(raw,"fit")=={"Direct":240, "Adjacent":45}
    apps=[apply(r) for r in raw]
    for key in ("application","metric"):
        assert len({re.sub(r"[\W_]+","",r[key].casefold()) for r in apps}) == 285
    assert [r["id"] for i,r in enumerate(apps) if raw[i]["fit"]!=r["fit"]] == ["M106","M175","M282"]
    assert tally(apps,"fit")=={"Direct":237,"Adjacent":48}
    assert tally(apps,"path")=={"Search":260,"Resolve":13,"Extend":12}
    assert tally(apps,"status")=={"Catalog":265,"Experiment":3,"Partner":7,"Removed":10}
    assert tally(apps,"lever")=={"Evidence":135,"Versions":58,"Offline":64,"Privacy":27,"Footprint":1}
    shortlist=[apps[i-1] for i in REVIEW]
    assert tally(shortlist,"fit")=={"Direct":14,"Adjacent":6}
    assert tally(shortlist,"path")=={"Search":20}
    assert len({k for i in REVIEW for k in keys(raw[i-1])})==37
    assert {i for i,r in enumerate(apps,1) if COMPLETE in r["guard"]}==INVENTORY
    assert all((PRIVACY in r["guard"])==(r["lever"]=="Privacy") for r in apps)
    assert all("one tenth" not in r["reject"] and "ten times" not in r["reject"] for r in apps)
    assert all(("seconds" in r["metric"].lower() or "minutes" in r["metric"].lower()) == (r["id"] not in {"M094","M283"}) for r in apps)
    assert all(i in RESOLVE for i,r in enumerate(apps,1) if r["path"]=="Resolve")
    assert all(i in EXTEND for i,r in enumerate(apps,1) if r["path"]=="Extend")
    assert "CAMIS" in apps[228]["advantage"] and "organizer" not in str(apps[228]).lower()
    assert "first" not in apps[217]["metric"]
    sectors = list(read("Deployment.psv","sector host opportunity counterexample measure refs".split()))
    assert len(sectors) == 19 and [s["sector"] for s in sectors] == list(tally(apps,"sector"))
    assert set(tally(apps,"sector").values())=={15}
    for s in sectors:
        ids = [r["id"] for r in apps if r["sector"]==s["sector"]]
        s["range"]=ids[0]+"–"+ids[-1]
        assert all(x in ids for x in re.findall(r"M\d{3}",s["opportunity"]))
    files=sorted(HERE.glob("*_sources.psv"))
    assert len(files)==15
    sources=[r for f in files for r in read(f.name,"key publisher title url supports".split())]
    sources.sort(key=lambda r:r["key"])
    by_url=defaultdict(list)
    links=defaultdict(list)
    for r in sources:
        url=urlsplit(r["url"])
        assert url.scheme=="https" and url.netloc and not re.search(r"\s",r["url"])
        by_url[r["url"]].append(r["key"])
    assert len(sources)==len({s["key"] for s in sources})==489
    assert len(by_url)==449
    for r in apps+sectors:
        assert len(set(keys(r)))==len(keys(r))
        for key in keys(r):
            links[key].append(r.get("id","Sector: "+r["sector"]))
    assert set(links)<={s["key"] for s in sources}
    for s in sources:
        k=s["key"]
        s["group"]=GROUPS[k[0]]
        s["used"]=", ".join(links[k]) or "Study background"
        s["aliases"]=", ".join(x for x in by_url[s["url"]] if x!=k)
        if k[0] in "ABCDEFGHIJ":
            assert links[k]
    return apps,shortlist,sectors,sources

def summary(apps,shortlist,sectors,sources):
    rowkeys={k for r in apps for k in keys(r)}
    return {
        "date":DATE, "applications":len(apps), "ids":[apps[0]["id"],apps[-1]["id"]],
        "unique_normalized_titles":len({re.sub(r"[\W_]+","",r["application"].casefold()) for r in apps}),
        "unique_normalized_metrics":len({re.sub(r"[\W_]+","",r["metric"].casefold()) for r in apps}),
        "sectors":len(sectors), "per_sector":tally(apps,"sector"),
        "workflow":tally(apps,"fit"), "paths":tally(apps,"path"), "levers":tally(apps,"lever"),
        "review":tally(apps,"status"), "review_workflow":tally(shortlist,"fit"),
        "reviewed_ids":[r["id"] for r in shortlist], "untested_hurdles":tally(apps,"target"),
        "source_keys":len(sources),"unique_exact_urls":len({r["url"]for r in sources}),
        "keys_linked_from_applications":len(rowkeys),
        "unique_urls_linked_from_applications":len({r["url"] for r in sources if r["key"] in rowkeys}),
        "references":"All application and deployment keys resolved in the register. No live HTTP checks."
    }

if __name__ == "__main__":
    print(summary(*load()))
