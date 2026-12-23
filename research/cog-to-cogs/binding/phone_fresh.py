"""Launch the frozen fresh.py collector under an isolated import name.

Its first phone launch stopped before opening ADB. The legacy handset
helper imports a different 'study'. Keep the probe's local module bound
to fresh.s, and free the unqualified name for the parent study.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fresh as f

if __name__ == "__main__":
    assert __debug__
    lab,serial = sys.argv[1:]
    lab = Path(lab).resolve()
    meta = f.r.load(f.OUT/"freeze.json")
    assert f.r.sha(f.OUT/"freeze.json")=="04b8a7a682999bf0cc50e53f5f469ba8979c0de1c50bf2140067f73d080e59bd"
    assert meta["source"]==f.sources() and meta["build"]==f.build(lab)
    vocab = {int(i):bytes.fromhex(v) for i,v in meta["pieces"].items()}
    assert meta["examples"]==f.json.loads(f.json.dumps(list(f.plan(vocab))))
    assert sys.modules["study"] is f.s
    del sys.modules["study"]
    f.handset(lab,meta["examples"],serial)
