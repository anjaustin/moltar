"""Run the confirmation follow-up in a new output directory."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe import Redirect, check
from bsuite_audit import checked_results


def lock():
    check()
    data = (HERE / "confirmation.sha256").read_bytes()
    for line in data.decode().splitlines():
        digest, name = line.split("  ")
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    return sha256(data).hexdigest()


def memory_len(baseline, faults, store):
    from bsuite import load_from_id
    from bsuite.baselines import experiment
    from run import Recorder
    from confirmed import Chain

    class Agent(Recorder):
        def record(self, observation, code):
            # The extra confirmation pairs widen the field from 8 to 12 bits.
            self.trace.extend(observation.tobytes())
            self.trace.append(code)
            self.trace.extend(self.circuit.bits.to_bytes(2, "little"))

        def update(self, timestep, action, new_timestep):
            if new_timestep.last():
                actual.append(int(new_timestep.reward))
                if len(actual) in invert:
                    new_timestep = new_timestep._replace(reward=-new_timestep.reward)
            super().update(timestep, action, new_timestep)

    signs = "".join((HERE.parent / "memory_len/cues.txt").read_text().split())
    for row in baseline["arms"]["learn"]["rows"]:
        n = row["length"]
        groups = [()]
        for case in faults:
            if case["length"] == n:
                k = case["fault"]
                groups.extend([(k,), (k, signs.index(case["sign"], k)+1)])
        for invert in groups:
            agent, actual = Agent("learn"), []
            agent.circuit = Chain()
            experiment.run(agent, load_from_id(row["id"]), 16)
            name = "-".join(map(str, (n, *invert)))
            store(name, agent.trace, dict(losses=[i for i, r in enumerate(actual, 1) if r < 0],
                                          replies=agent.circuit.bits >> 5 & 3))


def deep_sea(baseline, faults, store):
    from bsuite import load_from_id
    from bsuite.baselines import experiment
    from run import Recorder
    from confirmed import Sea
    from evidence import RECORD

    class Agent(Recorder):
        def __init__(self, n, saved, step, source, count):
            super().__init__(n, "linked", step*RECORD.size if not count else None)
            self.circuit = deepcopy(saved)
            self.reroute = {(j*(n+1)+step)*RECORD.size for j in range(count)}
            self.source = source

        def select_action(self, timestep):
            if len(self.trace) not in self.reroute:
                return super().select_action(timestep)
            old = self.circuit.closed
            self.circuit.closed = Redirect(old, 1 << self.source)
            try:
                return super().select_action(timestep)
            finally:
                self.circuit.closed = old

    for index, row in enumerate(baseline["arms"]["linked"]["rows"]):
        n = row["size"]
        stride = RECORD.size*(n+1)
        name = f"deep_sea/{index}"
        env = load_from_id(name)
        clean = Recorder(n, "linked")
        clean.circuit = Sea(n)
        first = 2*row["failures"]+1
        tests = [c for c in faults if c["size"] == n]
        save_at = {2*c["cut"]["report_episode"] for c in tests} | {first}
        saved = {}
        for k in range(1, first+12):
            if k in save_at:
                saved[k] = deepcopy(clean.circuit)
            experiment.run(clean, env, 1)

        def record(key, trace, start):
            rewards = [RECORD.unpack_from(trace, k-RECORD.size)[1] > 0
                       for k in range(stride, len(trace)+1, stride)]
            ref = clean.trace[(start-1)*stride:(start-1)*stride+len(trace)]
            assert len(ref) == len(trace)
            choices = sum((a ^ b) & 1 for a, b in
                          zip(trace[RECORD.size-1::RECORD.size], ref[RECORD.size-1::RECORD.size]))
            store(key, trace, dict(wins=sum(rewards), first=rewards.index(True)+1 if any(rewards) else None,
                                  changes=sum(bool(t & 8) for t in trace[RECORD.size-1::RECORD.size]),
                                  different_actions=choices))

        record(str(n), clean.trace, 1)
        for case in tests:
            step = case["step"]+1
            r, col = case["cut"]["sender"]
            source = r*n+col
            for count in (0, 1, 2):
                start = first if count else 2*case["cut"]["report_episode"]
                fork = Agent(n, saved[start], step, source, count)
                experiment.run(fork, env, 12 if count else 4)
                record(f"{n}-{step-1}-{count}", fork.trace, start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("memory_len", "deep_sea"))
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    here = HERE.parent / args.study
    sys.path[:0] = [str(here), str(repo)]
    import run
    import bsuite
    assert Path(bsuite.__file__).resolve() == repo / "bsuite/__init__.py"
    digest = lock()
    run.check(repo)
    baseline = checked_results(here)
    faults = json.loads((HERE / f"{args.study}.json").read_bytes())["cases"]
    args.out.mkdir(parents=True)
    results = {}

    def store(key, trace, row):
        with (args.out / f"{key}.zlib").open("xb") as f:
            f.write(zlib.compress(trace, 1))
        results[key] = dict(**row, trace=sha256(trace).hexdigest())

    trial = memory_len if args.study == "memory_len" else deep_sea
    trial(baseline, faults, store)
    run.check(repo)
    assert lock() == digest
    path = args.out / f"confirmed_{args.study}.json"
    doc = dict(inputs_sha256=digest, cases=results)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True)+"\n")
    print(path, len(results), sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
