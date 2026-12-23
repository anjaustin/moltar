"""Run the locked cellular panels. No stored pathway results needed."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from circuit import G, MAP_BITS, Net, SLOTS, shift
from engines import acquire, initial, literal
from panels import ALL, SWAP, WIDTH, forget, launch, paired, score, witness


def check():
    for line in (HERE/"inputs.sha256").read_text().splitlines():
        expected, name = line.split()
        if sha256((HERE/name).read_bytes()).hexdigest() != expected:
            raise ValueError("changed input: "+name)


def calibration_audit(net, word):
    """Post-acquisition only. The circuit never receives this log or the fields."""
    bits = initial(net, word).registers
    assert not any(bits[MAP_BITS:])
    rules = [sum(bits[4*q+x] << x for x in range(4)) for q in SLOTS]
    from fabric import gate
    probes = [gate(x & 1, x >> 1) for x in range(4)]
    fields = [G.settle_counts(0, (q % 16, q//16 % 8, q//128, 0, 0, 0)) & 255 for q in SLOTS]
    assert set(fields) == set(SLOTS)
    for q in SLOTS:
        for s in (fields[q], fields[q]+256):
            assert rules[q] == sum(probe.query(s) << x for x, probe in enumerate(probes))
            for p in range(3):
                assert G.walk(s, p)[0] % 256 == fields[shift(q, p)]
            assert G.settle_counts(s, (264, 28, 2, 0, 0, 0)) == s
    return dict(classes=len(set(fields)), rules=len(set(rules)), ones=sum(bits),
                checked_edges=512*3, learned_sha256=sha256(bytes(rules)).hexdigest())


def run():
    check()
    previous = json.loads((HERE.parent/"correction/results.json").read_bytes())
    net = Net()
    net.frame().check()
    size = net.inventory()
    word = acquire()
    empty = acquire(True)
    assert empty == 0
    result = dict(resources=size, map=calibration_audit(net, word), clock=literal(net, word))
    known = launch(net, word, (0,), mode=0)
    hidden = launch(net, word)
    fresh = list(hidden.records())
    panels = dict(known=score(known.records(), (0,)), hidden=score(fresh, ALL),
                  forget_known=score(forget(known), (0,)), forget_hidden=score(forget(hidden), ALL),
                  no_map=score(launch(net, empty).records(), ALL),
                  other=score(launch(net, word, donors=hidden.readings).records(), ALL))
    # Prior labels and positions are present in the old register file. Only the
    # projection wired into the new-task strobe may influence the new decision.
    lesson = launch(net, word, lesson=True)
    opening = list(lesson.records(1))
    assert opening == fresh[::WIDTH]
    result["first_task"] = [witness(w*WIDTH, ALL, row) for w, row in enumerate(opening)]
    for name, wiring in (("reuse", ALL), ("exchanged", SWAP)):
        carry = launch(net, word, wiring, mode=2, prior=lesson.end)
        trials = list(carry.records())
        panels[name] = score(trials, wiring)
        panels[name]["vs_fresh"] = paired(trials, wiring, fresh, ALL)
    result["panels"] = panels
    result["comparison"] = {}
    for name, old, copies in (("known", "known", 1), ("hidden", "tracking", 6)):
        row = panels[name]
        total = row["totals"]
        cost = total["changes"]+size["calibration_changes"]
        floor = previous["blind"]["stop_only_lower_bound"]*copies
        host = previous["routing"][old]
        result["comparison"][name] = dict(
            stop_only_bound=floor, changes_with_acquisition=cost,
            probes_with_acquisition=total["probes"]+size["calibration_probes"],
            decision_frames=total["probes"]//4,
            logical_ticks=size["ticks"]*(total["probes"]//4)+size["calibration_ticks"],
            host_changes=host["changes_including_failures"],
            host_with_acquisition=host["changes_including_failures"]+previous["calibration"]["pulses"],
            pass_direction=row["status"]["exact"] == copies*WIDTH and cost < floor)
    result["original_counter_known"] = previous["blind"]["original"]
    return result


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        sys.exit("usage: python3 -IBS compare.py")
    print(json.dumps(run(), sort_keys=True, indent=2))
