"""Run the frozen comparison once in a fresh directory, or verify both exports."""
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = ("PLAN.md", "PROTOCOL.md", "run.py", "gates.py", "speaker.py",
         "audit.py", "trials.py", "grade.py", "panels.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(portable):
    lock = json.loads((HERE/"lock.json").read_bytes())
    required = [HERE/n for n in FILES]
    required += [ROOT/"archive/research/ca_routing"/n for n in ("fabric.py", "learn.py")]
    required += [HERE.parent/"generation/pulse.py"]
    required += [ROOT/"research/colbert/knowledge"/(n+".txt") for n in
                 ("android_linux", "arm_architecture", "llm_quantization", "moltar", "vector_search")]
    if set(lock["inputs"]) != {str(p.relative_to(ROOT)) for p in required}:
        sys.exit("Wrong inventory")
    for p in required:
        if p.is_symlink() or digest(p) != lock["inputs"][str(p.relative_to(ROOT))]:
            sys.exit("Changed input: "+str(p))
    if not portable and digest(Path(sys.executable)) != lock["python"].get(sys.version.split()[0]):
        sys.exit("Unregistered Python binary; use --portable for a separate replay")


def main(args):
    if not __debug__ or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
        sys.exit("Run python3 -IBS run.py with assertions enabled")
    portable = args[:1] == ["--portable"]
    if portable:
        args = args[1:]
    if len(args) != 1:
        sys.exit("Usage: python3 -IBS run.py [--portable] NEW_DIRECTORY | --check")
    verify(portable)
    sys.path.insert(0, str(HERE))
    import gates
    from grade import Ledger, line
    import panels
    check = args == ["--check"]
    out = None if check else Path(args[0])
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    sink = None if check else (out/"cases.jsonl").open("xb")
    ledger = Ledger(sink)
    times, texts = {}, []
    start = perf_counter_ns()
    results = dict(lock=digest(HERE/"lock.json"), cells=gates.certify())
    try:
        for stage in ("gap", "agreement", "room", "english"):
            before = perf_counter_ns()
            fn = getattr(panels, stage)
            results[stage] = fn(ledger, texts) if stage == "english" else fn(ledger)
            times[stage] = perf_counter_ns()-before
            print(stage, "checked", file=sys.stderr, flush=True)
    finally:
        if sink:
            sink.close()
    verify(portable)
    results["ledger"] = ledger.summary()
    if out:
        assert digest(out/"cases.jsonl") == results["ledger"]["sha256"]
    assert len(texts) == 6*4*3*10
    outputs = {"english.jsonl":b"".join(map(line, texts))}
    results["english"]["output_sha256"] = sha256(outputs["english.jsonl"]).hexdigest()
    outputs["results.json"] = (json.dumps(results, sort_keys=True, indent=2)+"\n").encode()
    for name, content in outputs.items():
        if check:
            assert (HERE/name).read_bytes() == content, name
        else:
            (out/name).write_bytes(content)
    receipt = dict(python=sys.version.split()[0], binary=digest(Path(sys.executable)),
                   portable=portable, sys_platform=sys.platform, stage_ns=times,
                   elapsed_ns=perf_counter_ns()-start,
                   maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   cases=results["ledger"]["sha256"],
                   outputs={n:sha256(b).hexdigest() for n, b in outputs.items()})
    if out:
        (out/"measurement.json").write_bytes(line(receipt))
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
