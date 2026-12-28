"""Replay all exposed schedule assignments and structural controls on the native reader."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export
import validation as v
import host


def exclusions():
    """Exercise both routes and both clock orders at the support boundary."""
    bank, votes = export.seed(), export.calibration()
    for form in sorted(v.r.FORMS):
        pairs = [(a, b) for _, a, b in v.r.PROBES]
        pairs += [c.clocks for c, _ in v.reviews.examples() if v.r.form(c) == form]
        for a, b in pairs:
            for left, right in ((a, b), (b, a)):
                for bus in ["000"] + [p[0] for p in v.r.PROBES]:
                    c = v.r.synthetic(form, bus, left, right)
                    direct = v.verified.direct(bank, bus, c.body)
                    if direct:
                        answer = direct.time
                    else:
                        counts = v.r.support(c, votes[form])
                        answer = c.clocks[counts.index(max(counts))] if max(counts) >= v.e.SUPPORT else "ABSTAIN"
                    yield bus, c.body, answer


def replay(tool):
    assert export.render() == (export.HERE.parents[1]/"memory/departure_forms.h").read_text()
    v.locked()
    p0, guards0 = v.p0.d.panels()
    primary, guards1 = v.d.cases()
    fresh, guards2 = v.cases()
    revisions = [(x["route"],x["evidence"],x["gold"]) for x in p0 if x["split"] != "lessons"]
    revisions.extend((x["route"],x["body"],x["gold"]) for x in primary+fresh)
    controls = [(x["route"],x["evidence"],x["gold"]) for x in guards0] + guards1 + guards2
    assert len(revisions) == 4032 and len(controls) == 1792
    collisions = list(exclusions())
    assert len(collisions) == 2880 and any(gold == "ABSTAIN" for _, _, gold in collisions)
    rows = revisions+controls+collisions
    inputs = "".join(f"{text} When does bus {bus} leave now? Answer only HH:MM.\n"
                     for bus,text,_ in rows)
    answers = subprocess.check_output([tool, "--batch"], input=inputs, text=True).splitlines()
    assert len(answers) == len(rows)
    for row,actual in zip(rows,answers):
        assert row[2] == actual, (row,actual)
    panel = host.cases()
    inputs = "".join(q+"\n" for q, _ in panel)
    answers = subprocess.check_output([tool, "--batch"], input=inputs, text=True).splitlines()
    assert answers == [a or "BYPASS" for _, a in panel]
    print(f"PASS: generated roles and native replay of {len(revisions)} revisions, "
          f"{len(controls)} controls, {len(collisions)} support checks and {len(panel)} host cases")


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve())
