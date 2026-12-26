"""Validate published files and optionally recheck measurements from the supplied bundle."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from statistics import median
from urllib.parse import unquote, urldefrag
from zipfile import ZipFile

import Value_probe as probe
from build import roundtrip
from catalog import HERE, ROOT, OUT, load, summary

def archive_check(path):
    # Never execute an archive member or read customer data.
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==probe.OUTER
    with ZipFile(BytesIO(raw)) as outer:
        assert outer.testzip() is None
        prefix="moltar-determinism/results/"
        streams=[outer.read(prefix+filename+".txt")for filename in ("host-1","host-2","phone-1","phone-2")]
        assert len(set(streams))==1
        output_hash=sha256(streams[0]).hexdigest()
        assert output_hash=="ad6c32fc2f18631bcfd1def806dd37a29fdd84bf02b7f8f974f8cbd90b2f6849"
        assert len(streams[0].splitlines())==9273
        replay=json.loads(outer.read(prefix+"replay.json"))
        assert (replay["matching_routes"],replay["cross_device_bodies"],replay["bodies_per_comparison"])==(100,297,300)
        inner=outer.read("moltar-determinism/moltar-evidence-eb11543.zip")
    assert sha256(inner).hexdigest()==probe.INNER
    with ZipFile(BytesIO(inner)) as evidence:
        assert evidence.testzip() is None
        def member(name):return evidence.read("moltar-evidence/"+name)
        def read(name):return json.loads(member(name+".json"))
        samples=[int(v) for v in member("bench-phone.txt").splitlines() if v.isdigit()]
        assert len(samples)==101 and median(samples)==165000
        weights=member("final/evidence_weights.h")
        # The standalone API renamed only the include and dimension constant.
        moved=weights.replace(b'#include "evidence.h"',b'#include "moltar_evidence.h"')
        moved=moved.replace(b'EVIDENCE_FEATURES',b'MEV_ALIGNED_DIM')
        assert moved==(ROOT/"research/evidence/evidence_weights.h").read_bytes()
        count=len(re.findall(rb"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?",weights.split(b"static const double evidence_bias")[1]))
        assert count==19
        device=read("final-device-metrics")
        assert (device["test"]["projection"]["correct"],device["test"]["projection"]["rows"])==(312,336)
        assert device["reserve"]["projection"]["correct"]==device["reserve"]["maxsim"]["correct"]==16
        assert device["reserve"]["projection"]["rows"]==24
        mem=[r["rss_kib"] for r in read("android-memory") if r["mode"]=="off" and r["kind"]=="retriever"]
        gen=[r["hwm_kib"] for r in read("android-generator")["samples"] if r["mode"]=="off" and r["index"]==21]
        assert len(mem)==6 and len(gen)==3
        assert (round(median(mem)/1024,2),round(median(gen)/1024,2))==(403.54,493.69)
        def exact(rows,arm):
            return sum(r[arm]["body"]["response"].strip()==("UNKNOWN" if r["expected"] is None else str(r["expected"])) for r in rows)
        challenge=read("final/phone")[:60]
        assert len(challenge)==60
        challenge_result={arm:exact(challenge,arm) for arm in ("off","filter")}
        for arm in ("rule","full_linear","projection"):
            challenge_result[arm]=exact(read("controls"),arm)
        assert list(challenge_result.values())==[32,50,52,52,50]
        transfer=read("transfer-phone")
        assert len(transfer)==24
        modes={}
        for arm in ("off","filter"):
            def factual(r):
                expected=r["expected"]
                text=r[arm]["body"]["response"].strip()
                if expected is None:
                    return text=="UNKNOWN"
                # Two specific extra units were accepted in the original manual reading.
                return text==str(expected) or (expected,text) in {(26,"26 minutes"),(13,"13 km")}
            supported=sum(factual(r) for r in transfer if r["expected"] is not None)
            missing=sum(factual(r) for r in transfer if r["expected"] is None)
            ms=round(median(r[arm]["ns"] for r in transfer)/1e6,3)
            skips=sum(r[arm]["body"]["finish_reason"]=="abstain" for r in transfer)
            modes[arm]={"supported_of_12":supported,"missing_of_12":missing,"factual_of_24":supported+missing,
                        "exact_of_24":exact(transfer,arm),"median_ms":ms,"decoder_skips":skips}
        assert list(modes["off"].values())==[7,8,15,13,1345.595,0]
        assert list(modes["filter"].values())==[3,12,15,15,1087.528,12]
    payload=probe.payload(probe.load_rows(path))
    assert payload["model_B"]==437711392
    return {"scope":"Recalculated from archived output. No new Android inference, field trials or power tests.",
            "bundle_sha256":probe.OUTER,"evidence_sha256":probe.INNER,
            "resolver":{"identical_streams":len(streams),"lines_per_stream":9273,"sha256":output_hash},
            "matching_routes_of_100":replay["matching_routes"],"matching_bodies_of_300":replay["cross_device_bodies"],
            "scorer":{"doubles_including_bias":count,"coefficient_bytes":count*8,"warm_trials":len(samples),
                      "median_us":median(samples)/1000,"binary_reused":device["test"]["projection"],
                      "binary_reserve":device["reserve"]["projection"]},
            "separate_ordinary_median_peaks_MiB":{"retriever":round(median(mem)/1024,2),"parent":round(median(gen)/1024,2)},
            "challenge_exact_of_60":challenge_result,"transfer":modes,"two_model_files_B":payload["model_B"]}

def arithmetic():
    checkpoints=sum(v[0] for v in probe.MODELS.values())
    original=sum(f.stat().st_size for f in (ROOT/"research/colbert/knowledge").glob("*.txt"))
    assert original==24030 and checkpoints==437711392
    old,new=7262454,638128
    fixed=checkpoints+original
    values={"embedding_file_ratio":old/new,"including_models_and_original_text":(old+fixed)/(new+fixed),
            "M094_minimum_control_B_encoder_only_at_10x":10*probe.MODELS["LFM2-ColBERT-350M-Q4_0.gguf"][0],
            "whole_job_ratio_if_one_percent_accelerated_1000x":1/(.99+.01/1000),
            "hurdles":[10,100,1000],"median_HTTP_minimum_baseline_s":[round(4.133*k,4) for k in (10,100,1000)],
            "M217_analogue_mean_ceiling_s":[49.5/k for k in (10,100,1000)],
            "minimum_independent_incumbent_errors_zero_retained":[math.ceil(math.log(.05)/math.log1p(-1/k)) for k in (10,100,1000)]}
    assert values["minimum_independent_incumbent_errors_zero_retained"]==[29,299,2995]
    assert round(values["embedding_file_ratio"],2)==11.38
    assert round(values["including_models_and_original_text"],4)==1.0151
    return values

def published(data):
    a,h,d,b=data
    ids={r["id"]for r in a}
    urls={urldefrag(s["url"])[0] for s in b}
    web=OUT.with_suffix(".html").read_text(encoding="utf-8")
    payload=json.loads(web.split('id="records" type="application/json">',1)[1].split("</script>",1)[0])
    assert [payload[k]for k in ("apps","sectors","sources")]==[a,d,b]
    assert payload["order"]==[r["id"] for r in h]
    report=OUT.with_suffix(".md")
    docs=[report]+[ROOT/"journal"/("markets_"+s+".md")for s in ("raw","nodes","reflect","turbo","synth")]+[HERE/"Reproduce.md"]
    count=Counter()
    for p in docs:
        t=p.read_text(encoding="utf-8")
        assert "/private/" not in t and "/Users/" not in t
        assert set(re.findall(r"\bM\d{3}\b",t))<=ids
        for link in re.findall(r"\]\(([^)]+)\)",t):
            url,frag=urldefrag(link)
            if url.startswith("https://"):
                assert url in urls or url=="https://github.com/anjaustin/moltar",link
                count["registered_external_links_and_project_credit"]+=1
            else:
                file=(p.parent/unquote(url)).resolve()
                assert file.is_file() or file.is_dir() or file==HERE/"verification.json",link
                if file.suffix==".html" and frag:
                    assert frag in ids
                if file.suffix==".md" and frag:
                    anchors=[re.sub(r"[^\w\- ]","",title.strip().lower()).replace(" ","-") for title in
                             re.findall(r"^#+ (.+)$",file.read_text(encoding="utf-8"),re.M)]
                    assert frag in anchors,(frag,file.name,anchors)
                count["relative_links"]+=1
    text=report.read_text(encoding="utf-8")
    for key in ("fit","path"):
        for name,n in Counter(r[key]for r in a).items():
            assert f"{n} {name}" in text
    for fact in ("285","19 sectors","489","449","14 Direct / 6 Adjacent","260 Search","135 evidence","64 offline","58 version",
                 "27 privacy","30/32","29/32","32/32","15/24","165 µs","152 bytes","9,273","437,711,392","1.0151×",
                 "11.38×","403.54 MiB","493.69 MiB","1,345.595 ms","1,087.528 ms","41.33 s","413.3 s","4,133 s",
                 "4.95 s","0.495 s","0.0495 s","2,995","100/100","297/300","2,184,044,480"):
        assert fact in text,fact
    assert all(r["id"] in text for r in h)
    assert "20 reviewed" in web
    return {"documents":len(docs),"links":dict(count),"all_reviewed_ids_in_report":True,
            "checks":"Published HTML data equals reviewed records; paper totals, benchmark figures, relative links and external citation URLs checked. No remote access."}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,help="Original moltar-determinism-eb11543.zip")
    args=parser.parse_args()
    data=load()
    results=summary(*data)
    results["workbook"]=roundtrip(data)
    results["publication"]=published(data)
    results["threshold_arithmetic"]=arithmetic()
    results["host_fts5"]=probe.fts()
    test=results["host_fts5"]["porter unicode61"]["knowledge"]
    assert [test["FOLLOWUP"]["first"],test["FOLLOWUP"]["top5"],test["INITIAL"]["first"]]==[29,32,11]
    results["browser"]=json.loads((HERE/"webchecks.json").read_text(encoding="utf-8"))
    assert results["browser"]["network_requests"]==results["browser"]["page_errors"]==0
    if args.bundle:
        results["recorded_experiment"]=archive_check(args.bundle)
        (HERE/"verification.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    else:
        print("No bundle supplied. Rechecked published files and FTS5; retained the previous archive log.")
    print("PASS",results["applications"],"applications;",results["source_keys"],"source keys;",results["publication"])
