"""Validate the later release, its native checks and its new raw traces."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import final
import recount

r = final.r
OUT = final.OUT
CHECKS = OUT.parent/"transfer-checks"
LOCKS = {
    "transfer":final.LOCK,
    "transfer-final":"b8fef65f9bb93d1f2ed92de03fafced5cae999f113cce1495c7d5f31fe178749",
    "transfer-parity":"afdb69b3d00614c40b0e01d94f7387d202dec4f1e24ee57000f53d2f733771db",
    "transfer-diagnostic":"e559432e78ca3785aca6e258fbe690d9e4febb99e16019340f8e1bf7b4b02ebd",
    "markers-before":"1ae579e88cc4f15e9566c608fe8df7ac703495de0e2aabc8a0fa8498a56f2440",
    "markers-after":"0cc27ab984417874764a563c6e108ceefba3d5277daf9240b30cabdd756c93d0",
    "extended":"a09ac5079a440af4d6bb16e6d07493087dd338f036db84f917512837145a4e36",
    "prose":"e9ddee6f3f6f4409f23ac5d1279b7d9830dd839ef080e600e77b55ca8d476e17",
    "frames":"e36dbd938bc44718fd6bcafb0219ad5f9c7a41cabb6fe59cb458e77341ead3f2",
    "clauses":"c4a8c55f58939fb1ea808549e9063069014faa9d364e46c3b5bf9867ac0f8189",
}


def checks():
    assert r.sha(CHECKS/"SHA256SUMS")=="d1837044c4ed67309f5218b16e49ec763b86f2429b2e0adaf32130a46e8cf2eb"
    for line in (CHECKS/"SHA256SUMS").read_text().splitlines():
        h,k = line.split("  ")
        assert r.sha(CHECKS/k)==h
    for v in ("normal","scalar","san"):
        assert (CHECKS/(v+".passes")).read_text().count("PASS:")==23
    for name in ("boundaries","inventory","partial"):
        assert (CHECKS/(name+"-opt.log")).read_bytes()==(CHECKS/(name+"-san.log")).read_bytes()
    assert (CHECKS/"model-bin.json").read_bytes()==(CHECKS/"model-san.json").read_bytes()
    d = r.load(CHECKS/"model-bin.json")
    assert d["stress"]==dict(requests=528,turns=256,conflicts=272,busy=0,reused=264,snapshots=33,restart=True)
    assert [x["tokens"] for x in d["long_answers"]]==[1683,724]
    assert d["byte_boundary"]=={"507":65536,"stored":65535}
    def strip_times(obj):
        if isinstance(obj,list):
            return [strip_times(v) for v in obj]
        if isinstance(obj,dict):
            return {k:strip_times(v) for k,v in obj.items() if k not in ("median_us","search_us","wall_ns")}
        return obj
    a,b = (strip_times(r.load(CHECKS/f"retrieval-{v}.json")) for v in ("bin","san"))
    assert a==b and a["gguf_sha256"]==r.MODELS[r.ENC]
    assert [(a[k]["first"],a[k]["top5"]) for k in ("initial","followup","fresh")]==[(17,20),(30,32),(8,8)]
    print("Native, browser, stress, retrieval and boundary checks match")


def markers():
    for suffix,folder,errors in (("before",final.BASE,1385),("after",OUT,0)):
        original = r.load(folder/"freeze.json")
        path = OUT.parent/("markers-"+suffix)
        test = r.load(path/"freeze.json")
        assert test["files"]=={k:h for k,h in original["source"].items()
                               if k.startswith("research/") and not k.endswith("/transfer/final.py")}
        assert test["reader"]==original["build"]["bin/fact-tool"]
        lines = (path/"answers.tsv").read_text().splitlines()
        assert len(test["cases"])==len(lines)==1960
        neg = Counter()
        for case,line in zip(test["cases"],lines):
            reason,decision,mask,answer = line.split("\t")
            if case[-1]:
                assert [reason,decision,mask,answer]==["supported","replace","1",case[-1]]
            elif reason!="source":
                neg[reason]+=1
            else:
                assert decision=="defer" and mask=="0"
        assert sum(neg.values())==errors
        print(suffix,"negative failures",dict(neg))


def traces():
    path = HERE/"final.tsv"
    assert r.sha(path)=="20c80dffc170d7eb67cd70b3a75e0fd0eca039837c847e2ebf1433be3e6e76c2"
    vocab = {}
    for row in path.read_text().splitlines():
        i,end,piece = row.split("\t")
        assert int(end)==(int(i)==7) and int(i) not in vocab
        vocab[int(i)] = bytes.fromhex(piece)
    used = set()
    for c in r.load(OUT/"freeze.json")["panel"]:
        i = c["i"]
        a,b = (r.load(OUT/device/f"{i}-stream.json") for device in ("host","phone"))
        assert all(a[k]==b[k] for k in ("events","snapshot","reply"))
        assert a["trace"]["prompt"]==b["trace"]["prompt"]
        assert (a["trace"]["ids"]!=b["trace"]["ids"])==(i==90)
        for row in (a,b):
            x = row["trace"]
            used.update(x["ids"]+x["prompt"])
            assert x["prompt"][0]==1 and x["ids"][-1]==7 and 7 not in x["ids"][:-1]
            assert b"".join(vocab[j] for j in x["ids"][:-1]).hex()==x["draft"]
            assert b"".join(vocab[j] for j in x["prompt"][1:])==recount.prompt(c,row["reply"])
            assert 0<x["native_ns"]<=row["complete_ns"] and 0<=x["retrieve_ns"]<=x["native_ns"]
            assert recount.turn(bytes.fromhex(row["snapshot"]))==c["history"]+[[c["question"],c["expected"]]]
    assert used==vocab.keys()
    print("514 stream traces decoded with",len(used),"pieces; 257 matched strict answers and saved turns")
    for device in ("host","phone"):
        for start in (0,100):
            rows = [r.load(OUT/device/f"{i}-stream.json") for i in range(start,start+100)]
            ns = [[y["first_text_ns"],y["complete_ns"],x["native_ns"],x["retrieve_ns"],x["read_ns"],
                   y["complete_ns"]-x["native_ns"]+x["write_ns"],y["ticket_ns"]] for y in rows for x in [y["trace"]]]
            print(device,start,"first, complete, native, retrieval, reader, residual, ticket ns",list(map(median,zip(*ns))))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==1
    for name,h in LOCKS.items():
        folder = OUT.parent/name
        assert r.sha(folder/"records.lock")==h and final.t.hashes(folder)==r.load(folder/"records.lock")
    final.check()
    checks()
    markers()
    traces()
