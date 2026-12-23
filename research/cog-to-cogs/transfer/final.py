"""Post-audit regression. Keep the scores and exact original records fixed.

RAW: the first run mishandled placeholders outside the panel. NODES:
change only reserved words, history packing and legacy index handling,
plus tests. REFLECT: a reader repair must preserve all old answers,
including abstentions, prompts, sampled tokens, citations, deltas and V3.
Check real ingestion on six placeholder pairs, with a legitimate name
or independent identifier on the other side. SYNTHESIZE: repeat all 245
streams and the complete 6,000-story batch on both systems. Also require
unchanged default JSON and V3 on the 245 original host inputs. Compare
release JSON on all additional requests. No new semantic grades or
claims about transfer. Freeze before new ingestion. Do not alter a run.
"""
from pathlib import Path
import hashlib
import shutil
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import trial as t

r = t.r
BASE = t.ROOT/"transfer"
OUT = t.ROOT/"transfer-final"
LOCK = "ca508ff657c765fd656bf2125b8eadb03fc7686d306b7cedd7dab34368157665"
DIFF = {"research/memory/"+name for name in ("facts.c","movement.h","chat.c","test_facts.c","test_chat.c")}
DIFF.add("research/colbert/moltar_rag.c")


def sources():
    files = t.sources()
    assert r.sha(BASE/"records.lock")==LOCK
    assert {k for k,h in r.load(BASE/"freeze.json")["source"].items() if files[k]!=h}==DIFF
    return {**files,str(Path(__file__).resolve().relative_to(r.ROOT)):r.sha(Path(__file__)),
            "build/cog-to-cogs/transfer/records.lock":LOCK}


def panel():
    cs = t.panel()
    assert cs==r.load(BASE/"freeze.json")["panel"]
    for q,src,name,normal,expected in (
        ("What is the capital of Zed?","The capital of Zed is {}.","Unspecified","Oslo","The capital of Zed is Oslo."),
        ("Who is the medic on the Fox crew?","The medic on the Fox crew is {}.","Nobody","Nora","Nora"),
        ("Which cabin is Jo staying in?","Jo is staying in the {} cabin.","UNKNOWN","Unknownford","Jo is staying in the Unknownford cabin."),
        ("Where does bus R go?","Bus R goes to {}.","IT","Hill","Bus R goes to Hill."),
        ("Where is Jo?","Jo moved to the {}.","nowhere","loft","loft"),
        ("Where is Jo?","Jo went to the pier. {} went to the loft.","Unidentified","Nora","pier"),
    ):
        for word,reason,text in ((name,"source",t.SOURCE),(normal,"supported",expected)):
            cs.append(dict(i=len(cs),question=q,docs=[src.format(word)],history=[],reason=reason,expected=text))
    assert len(cs)==257
    return cs


def arms(i,phone):
    return ["stream","release"] if i>=245 else ["stream"] if phone else ["stream","off"]


def prepare(lab):
    cs = r.check(lab,OUT)
    old = r.load(BASE/"indexes.json")["files"]
    assert old==r.index_files(BASE)
    shutil.copytree(BASE/"inputs",OUT/"inputs")
    for c in cs[245:]:
        index = OUT/f"inputs/{c['i']}/index"
        index.parent.mkdir()
        src = lab/"new.txt"
        src.write_text(c["docs"][0])
        sp.run([lab/"bin/moltar_rag_native","ingest",src,index,"native",lab/r.ENC],
               env=r.environment(lab),capture_output=True,timeout=180,check=True)
        assert (index/"chunk_0.txt").read_text()==c["docs"][0]
    files = r.index_files(OUT)
    assert all(files[k]==v for k,v in old.items())
    r.save(OUT/"indexes.json",dict(freeze=r.sha(OUT/"freeze.json"),utc=r.now(),files=files))
    with (OUT/"inputs/stories.tsv").open("rb") as f, (OUT/"host.tsv").open("xb") as dst:
        sp.run([lab/"bin/stories"],stdin=f,stdout=dst,check=True)
    print(r.sha(OUT/"indexes.json"),len(files))


def check():
    f,idx = (r.load(OUT/name) for name in ("freeze.json","indexes.json"))
    assert f["source"]==sources() and f["panel"]==panel()
    assert r.sha(OUT/"freeze.json")==idx["freeze"] and idx["files"]==r.index_files(OUT)
    assert t.hashes(BASE)==r.load(BASE/"records.lock")
    assert all(idx["files"][k]==v for k,v in r.load(BASE/"indexes.json")["files"].items())
    removed = {}
    for folder in (OUT/"phone").glob("visit-*"):
        setup,receipt = (r.load(folder/name) for name in ("setup.json","cleanup.json"))
        assert setup["freeze"]==idx["freeze"] and receipt["absent"] and not (folder/"owner.json").exists()
        assert receipt["before"]["identity"]==["2000","devonn","34"]
        assert receipt["before"]["links"]==[] and receipt["before"]["names"]=="4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
        for k in ("identity","config","links","names"):
            assert receipt["before"][k]==receipt["after"][k]
        for k,h in setup["staged"].items():
            assert h==receipt["removed"][k]==(idx["files"].get(k) or f["build"][k if k in r.MODELS else "android/bin/"+k])
        removed.update(receipt["removed"])
    for platform in ("host","phone"):
        mobile = platform=="phone"
        assert (OUT/(platform+".tsv")).read_bytes()==(BASE/"host.tsv").read_bytes()
        total = 0
        for c in f["panel"]:
            i = c["i"]
            stream = r.load(OUT/platform/f"{i}-stream.json")
            trace = stream["trace"]
            assert trace["ids"][-1]==7 and 7 not in trace["ids"][:-1]
            assert 0<stream["first_text_ns"]<=stream["complete_ns"]
            if i<245:
                original = r.load(BASE/platform/f"{i}-stream.json")
                assert all(stream[k]==original[k] for k in ("reply","events","snapshot")), (platform,i)
                assert all(trace[k]==original["trace"][k] for k in ("prompt","ids","draft")), (platform,i)
            else:
                v = stream["reply"]["verification"]
                good = c["reason"]=="supported"
                assert v["reason"]==c["reason"] and v["mode"]=="strict"
                assert v["passage_ids"]==([0] if good else []) and v["history_ids"]==[]
                assert v["decision"]==t.score.decision(v["reason"],bytes.fromhex(trace["draft"]).decode()==c["expected"])
                assert stream["events"]==[dict(type="delta",text=c["expected"]),dict(type="done",result=stream["reply"])]
            for arm in arms(i,mobile):
                total += 1
                name = f"{i}-{arm}"
                row = r.load(OUT/platform/(name+".json"))
                assert row["reused"] and row["arm"]==arm and row["i"]==i
                if mobile:
                    assert row["state"]["Thermal Status"]=="0" and row["state"]["BatteryLevelLow"]=="false"
                    assert hashlib.sha256(bytes.fromhex(row["snapshot"])).hexdigest()==removed[name+".v3"]
                if arm=="off":
                    ref = r.load(BASE/f"host/{i}-old.json")
                    assert "verification" not in row["reply"]
                else:
                    ref = stream
                    assert row["reply"]["response"]==c["expected"]
                assert row["reply"]==ref["reply"] and row["snapshot"]==ref["snapshot"]
                assert row["reply"]["finish_reason"]=="stop" and row["reply"]["stored"]
                t.score.snapshot(row,c,row["reply"]["response"])
        assert total==len(list((OUT/platform).glob("*.json")))
        print(platform,total,"requests; 245 strict replications, six negative and six positive controls, 6000 batch matches")


if __name__=="__main__":
    assert __debug__
    r.PROGRAMS = [*r.PROGRAMS,"stories"]
    r.arms,r.panel,r.source = arms,panel,sources
    action,*args = sys.argv[1:]
    if action in ("seal","check"):
        if action=="seal":
            r.save(OUT/"records.lock",t.hashes(OUT))
        assert t.hashes(OUT)==r.load(OUT/"records.lock")
        check()
        print(r.sha(OUT/"records.lock"))
    else:
        lab = Path(args[0]).resolve()
        if action=="freeze":
            r.freeze(lab,OUT)
        elif action=="prepare":
            prepare(lab)
        elif action=="host":
            r.host(lab,OUT)
        else:
            assert action=="phone"
            t.handset(lab,OUT,args[1])
