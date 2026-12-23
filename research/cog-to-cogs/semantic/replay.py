"""Replay the first trial. Keep the frozen dict_values timing error intact."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import review as v

RECORDS = "3672820c410a540828db6d861a541472b4e7fb6d4e509cb3fdc6fe1810e16c42"


def first(path):
    v.verify_prior()
    assert v.r.sha(v.r.OUT/"records.lock")==RECORDS
    data = v.p.panels(path)
    timing = v.s.timing
    try:
        # score.py:65 indexes its argument. Model rows were passed as
        # dict.values(), unlike the list supplied by the memory arm.
        v.s.timing = lambda key,rows: timing(key,list(rows))
        memory,model = v.s.check(data)
    finally:
        v.s.timing = timing
    for dev in ("host","phone"):
        v.audit_first(data,memory[dev],model[dev])
    return data,memory,model


if __name__=="__main__":
    assert __debug__
    first(Path(sys.argv[1]))
