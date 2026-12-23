"""Rebuild, read DROP afresh and check every observation except timings."""
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_identity

c = test_identity.c
r = c.r


def replay(path, reference, sanitize=False):
    groups = list(c.phases(path))
    assert reference["cases"]==r.digest(r.encoded(groups))
    assert reference["sessions"]==len(groups)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        test_identity.compile_tools(root,sanitize)
        calc = sp.check_output([root/"structured"],input=c.signed(groups))
        assert r.digest(calc)==reference["structured"]
        assert len(calc.splitlines())*7==reference["calculations"]
        print(reference["calculations"],"calculations checked with supplied facts")
        for tool in c.lock.READERS:
            writes = queries = 0
            digests = {}
            for batch in groups:
                name,step,_ = batch
                docs,questions = c.requests(*batch)
                db = root/f"{tool}-{name}.db"
                digests[f"{name}-{step}"] = c.rerun.phase(root/tool,db,docs,questions)
                writes += len(docs)
                queries += sum(map(len,questions.values()))
            assert digests==reference["observations"][tool]
            assert writes==reference["writes"] and queries==reference["queries"]
            print(tool,len(groups),"restarts,",writes,"revisions,",queries,"answers and citations matched")


if __name__=="__main__":
    if not __debug__ or len(sys.argv) not in (2,3) or sys.argv[2:] not in ([],["--san"]):
        sys.exit("usage: python3 -IB replay_identity.py DROP.zip [--san]")
    replay(Path(sys.argv[1]),r.load(c.HERE/"results.json"),bool(sys.argv[2:]))
