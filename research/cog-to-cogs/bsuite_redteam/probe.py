"""Live one-frame interventions; separate from both public sweeps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bsuite_audit import checked_results, read_trace


def check():
    lock = (HERE / "inputs.sha256").read_bytes()
    for line in lock.decode().splitlines():
        digest, name = line.split("  ")
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    return sha256(lock).hexdigest()


def save(path, trace):
    with path.open("xb") as f:
        f.write(zlib.compress(trace, 1))
    return sha256(trace).hexdigest()


def chain(index, row, raw, out):
    from bsuite import load_from_id
    from bsuite.baselines import experiment
    from run import Recorder

    class Invert(Recorder):
        def update(self, timestep, action, new_timestep):
            if new_timestep.last():
                self.actual.append(int(new_timestep.reward))
                if len(self.actual) == fault:
                    new_timestep = new_timestep._replace(reward=-new_timestep.reward)
            super().update(timestep, action, new_timestep)

    n = row["length"]
    stride = 14*(n+2)
    original = read_trace(raw / "learn" / f"{n}.zlib", 10000*stride, row["trace_sha256"])
    signs = "".join((raw / "cues.txt").read_text().split())
    start = max(signs.index(c) for c in "+-")+1
    records = []
    for sign in "+-":
        fault = signs.index(sign, start)+1
        agent = Invert("learn")
        agent.actual = []
        experiment.run(agent, load_from_id(f"memory_len/{index}"), 16)
        assert len(agent.actual) == 16 and agent.actual[fault-1] == 1
        assert agent.trace[:fault*stride-2] == original[:fault*stride-2]
        assert agent.trace[fault*stride-2] == 2
        records.append(dict(length=n, sign=sign, fault=fault, actual=agent.actual,
                            trace=save(out / f"{n}-{fault}.zlib", agent.trace)))
    return records


class Redirect:
    """Temporarily change the observation wire to D for the two read drives."""
    def __init__(self, pair, target):
        self.pair, self.target, self.reads = pair, target, 0

    def drive(self, mask):
        self.reads += 1
        return self.pair.drive(self.target if self.reads <= 2 else mask)


def sea(index, row, raw, out):
    from bsuite import load_from_id
    from bsuite.baselines import experiment
    from evidence import END, RECORD, compare
    from run import Recorder

    class Misroute(Recorder):
        def select_action(self, timestep):
            if len(self.trace) != wrong_at:
                return super().select_action(timestep)
            original_pair = self.circuit.closed
            self.circuit.closed = probe = Redirect(original_pair, 1 << sender)
            try:
                action = super().select_action(timestep)
                assert probe.reads == 5
                return action
            finally:
                self.circuit.closed = original_pair

    n, win = row["size"], row["first_win"]
    width = RECORD.size
    stride = (n+1)*width
    original = read_trace(raw / "linked" / f"{n}.zlib", 10000*stride, row["trace_sha256"])
    start = (win-1)*stride
    route = [p for p, _, _ in RECORD.iter_unpack(original[start:start+stride]) if p != END]
    first_visit, records = {}, []
    for i, (sender, _, taps) in enumerate(RECORD.iter_unpack(original[:start])):
        at = i*width
        if sender == END:
            continue
        first_visit.setdefault(sender, i//(n+1))
        if taps & 30 != 14:
            continue
        receiver = RECORD.unpack_from(original, at-width)[0]
        if receiver not in route:
            continue
        step = route.index(receiver)
        case = f"{n}-{step}"
        env_id = f"deep_sea/{index}"
        cut = Recorder(n, "linked", at)
        experiment.run(cut, load_from_id(env_id), win+1)
        diff = compare(original, cut.trace, n, at)
        assert save(out / f"{case}-cut.zlib", cut.trace) == diff["blocked_sha256"]

        wrong_at = start+(step+1)*width
        wrong = Misroute(n, "linked")
        experiment.run(wrong, load_from_id(env_id), win+11)
        assert original[:wrong_at+width-1] == wrong.trace[:wrong_at+width-1]
        old = original[wrong_at+width-1]
        delivered = wrong.trace[wrong_at+width-1]
        assert not old & 6 and delivered & 6 == 6
        tail = wrong.trace[start:]
        wins = [int(RECORD.unpack_from(tail, k*stride-width)[1] > 0) for k in range(1, 13)]
        records.append(dict(size=n, step=step, first_visit=first_visit[receiver] == i//(n+1),
                            cut=diff, wrong_wins=wins, wrong_taps=delivered,
                            changes=sum(bool(c & 8) for c in tail[width-1::width]),
                            wrong_sha256=save(out / f"{case}-wrong.zlib", wrong.trace)))
    return records


def job(study, repo, index, row, raw, out):
    sys.path[:0] = [str(HERE.parent / study), str(repo)]
    import bsuite
    assert Path(bsuite.__file__).resolve() == repo / "bsuite/__init__.py"
    with (out / f"{index}.log").open("x") as log, redirect_stdout(log):
        run = chain if study == "memory_len" else sea
        return run(index, row, raw, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("memory_len", "deep_sea"))
    for key in ("repo", "raw", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    here = HERE.parent / args.study
    sys.path.insert(0, str(here))
    import run
    repo = args.repo.resolve()
    lock = check()
    run.check(repo)
    baseline = checked_results(here, args.raw)
    args.out.mkdir(parents=True)
    mode = "learn" if args.study == "memory_len" else "linked"
    rows = baseline["arms"][mode]["rows"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(job, args.study, repo, i, row, args.raw, args.out)
                for i, row in reversed(list(enumerate(rows)))]
        cases = [case for work in reversed(jobs) for case in work.result()]
    if mode == "linked":
        assert len(cases) == 295 and sum(c["first_visit"] for c in cases) == 274
        assert [c["cut"] for c in cases if not c["first_visit"]] == baseline["single_message"]
    else:
        assert len(cases) == 46
    run.check(repo)
    assert check() == lock
    result = dict(inputs_sha256=lock, cases=cases)
    path = args.out / f"{args.study}.json"
    path.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n")
    print(path, len(cases), sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
