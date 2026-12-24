"""Check the recordings, preserve the failed and successful decisions together."""
from hashlib import file_digest
from pathlib import Path
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from reconstruct import receipts
from score import HERE, LOCAL, inputs
from stream import ROOT, digest, load, save, sources


def archive(out,name,files):
    output=out/(name+".zip")
    with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files:
            z.write(p,p.resolve().relative_to(ROOT))
    with zipfile.ZipFile(output) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(files)
        for n in z.namelist():
            with z.open(n) as f:
                assert file_digest(f,"sha256").hexdigest()==digest(ROOT/n)
    sha=digest(output)
    with (out/(output.name+".sha256")).open("x") as f:
        print(sha,output.name,sep="  ",file=f)
    print("Verified",len(files),"entries",sha,output.stat().st_size)


def collect(base,old,audit,out):
    seal,result=receipts(base)
    assert result["inputs"]==inputs(base/"run",old,audit)
    checks={}
    extra=[]
    for name,script in (("recount","recount"),("reconstruction","reconstruct"),("trace","trace")):
        path=base/(name+".json")
        check=checks[name]=load(path)
        assert check["trace" if name=="trace" else "reader"]==digest(HERE/(script+".py"))
        if name=="recount":
            assert check["checkpoint"]==digest(base/"run/sealed.json")
            assert check["decisions"]==seal["tape"]["units"]
            assert all(seal["learning"][k]==v for k,v in check["checks"].items())
        else:
            assert check["validation"]==digest(base/"eval/validation.json")
        extra.append(path)
    assert checks["reconstruction"]["common"]==digest(LOCAL/"replay.py")
    for name,c in checks["reconstruction"]["decisions"].items():
        assert c["correct"]==result["forced"]["scores"][name]["text"]["correct"]
        assert c["responses"]==result["prompts"]
    scripts=[HERE/n for n in ("recount.py","reconstruct.py","trace.py","generate.py","score.py","collect.py")]
    scripts.extend(LOCAL/n for n in ("evaluate.py","replay.py","results.json"))
    hashes=seal["sources"] | sources(scripts)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"results.json",dict(training=seal,validation=result,sources=hashes,**checks))
    files=[ROOT/n for n in hashes]
    files.extend(p for d in ("tape","run","eval") for p in sorted((base/d).rglob("*")) if p.is_file())
    archive(out,"wikitext2-consequences",files+extra+[out/"results.json"])


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=5:
        sys.exit("python -IB collect.py EXPERIMENT PREVIOUS_EXPERIMENT ORIGINAL_AUDIT NEW_OUT")
    collect(*map(Path,sys.argv[1:]))
