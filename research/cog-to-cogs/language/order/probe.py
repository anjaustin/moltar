"""Separately locked order intervention and availability audit. Requires cases.jsonl."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def verify():
    if not __debug__ or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
        sys.exit("Use python3 -IBS probe.py [--portable] PATH_TO_CASES")
    lock = json.loads((HERE/"lock.json").read_bytes())
    if set(lock) != {"PLAN.md", "ordered.py", "probe.py", "recount.py", "../lock.json", "../results.json"}:
        sys.exit("Wrong inventory")
    for name, digest in lock.items():
        p = HERE/name
        if p.is_symlink() or sha256(p.read_bytes()).hexdigest() != digest:
            sys.exit("Changed input "+name)
    sys.path[:0] = [str(HERE), str(STUDY)]
    import run
    run.verify(sys.argv[1:2] == ["--portable"])


def variants(invert):
    from trials import sentence
    old = sentence(4, 0, "farmer", 1, 0, 1, invert)
    new = sentence(4, 0, "farmer", 1, 1, 1, invert)
    agree = sentence(4, 0, "farmer", 0, 0, 1, invert)
    yield "none", []
    yield "agree", [agree[1]]
    yield "first", [old[1]]
    yield "last", [old[2]]
    for i, j in product((0, 1), repeat=2):
        yield "FL"[i]+"FL"[j], [old[i+1], new[j+1]]
    yield "contradiction", [old[1], old[2]]


def embedded(invert):
    from trials import sentence
    for c in (0, 1):
        pair = []
        for n, clause in enumerate((b"the doctors think ", b"the doctor thinks ")):
            sample = sentence(0, n, "singer", 1-n, c, 1, invert)
            pair.append(tuple(clause+s for s in sample))
        yield "embedded", 1, pair


def run(cases):
    import ordered
    import trials
    from recount import recount
    from speaker import Speaker

    original = json.loads((STUDY/"results.json").read_bytes())
    assert original["lock"] == sha256((STUDY/"lock.json").read_bytes()).hexdigest()
    audit = recount(cases, original)
    cells = ordered.certify()
    scores, controls, evidence = defaultdict(Counter), defaultdict(Counter), {}
    checks = total = 0
    receipt = sha256()
    for invert, reverse in product((0, 1), repeat=2):
        lessons = trials.agreement(invert)
        if reverse:
            lessons.reverse()
        model = Speaker([(s, 0) for s in lessons], 0, "learn")
        assert model.storage() == original["agreement"]["first_fit"]["learn"]["storage"]
        agent = ordered.Order(model)
        probes = list(trials.agreement_probes(invert))+list(embedded(invert))
        for local, (variant, extra) in product((False, True), variants(invert)):
            group = ("local/" if local else "shared/")+variant
            agent.start(local)
            for s in lessons:
                agent.teach(s)
            base = len(agent.witnesses)
            for s in extra:
                assert s not in lessons
                agent.teach(s)
            taps = {model.words[k].decode():agent.policy[k if local else None] for k in agent.keys}
            snapshot = dict(base=base, extra=len(agent.witnesses)-base, retained=taps,
                            order_bits=2*len(agent.policy), latch_bits=2*model.offset*len(agent.keys))
            assert snapshot == evidence.setdefault(group, snapshot)
            for index, (kind, reps, pair) in enumerate(probes):
                role = kind in ("roles", "embedded")
                for swap in ((False, True) if kind == "roles" else (False,)):
                    tag = group+"/"+kind
                    if role:
                        tag += "/"+pair[0][0].decode().split()[-1]
                    if swap:
                        tag += "/swap"
                    data = (scores if role else controls)[tag]
                    hits, other = [], []
                    for prompt, expected, alternate in pair:
                        assert expected not in lessons+extra and alternate not in lessons+extra
                        status, emitted = agent.generate(prompt, swap)
                        full = model.codec.delimiter.join([prompt]+emitted)
                        hits.append(status == "end" and full == expected)
                        other.append(status == "end" and full == alternate)
                        data[status] += 1
                        total += 1
                        receipt.update(json.dumps([invert, reverse, group, index, kind, reps, swap,
                                                  prompt.hex(), expected.hex(), alternate.hex(),
                                                  status, full.hex()], separators=(",", ":")).encode()+b"\n")
                    data.update(cases=2, pairs=1, first=sum(hits), last=sum(other),
                                first_pairs=int(all(hits)), last_pairs=int(all(other)))
        checks += agent.checks
    return dict(lock=sha256((HERE/"lock.json").read_bytes()).hexdigest(),
                recount=audit, cells=cells, evidence=evidence, scores=scores, controls=controls,
                generations=total, sequence_checks=checks, sha256=receipt.hexdigest())


if __name__ == "__main__":
    verify()
    if len(sys.argv) != 2+int(sys.argv[1:2] == ["--portable"]):
        sys.exit("Pass the original cases.jsonl")
    result = run(Path(sys.argv[-1]))
    verify()
    print(json.dumps(result, sort_keys=True, indent=2))
