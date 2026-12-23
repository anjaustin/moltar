"""Run only bsuite memory_len. Write a new evidence directory on every run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zlib

HERE = Path(__file__).resolve().parent
REV = "028dede719da6a4872acf87ed13df5ade7dfd98f"
sys.path.insert(0, str(HERE))
from chain_switches import Circuit, MODES, PRIME, TICKS


def check(repo):
    if not __debug__ or sys.byteorder != "little":
        raise RuntimeError("requires assertions and a little-endian host")
    for manifest, root in (("inputs.sha256", HERE), ("upstream.sha256", repo)):
        for line in (HERE / manifest).read_text().splitlines():
            digest, name = line.split("  ")
            assert sha256((root / name).read_bytes()).hexdigest() == digest, name
    for line in (HERE / "requirements.txt").read_text().splitlines():
        package, pin = line.split("==")
        assert version(package) == pin, package
    git = ["git", "-C", str(repo)]
    assert subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == REV
    assert not subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=all",
                                              "--", "bsuite"])


class Recorder:
    """Adapter to the upstream baseline loop. The trace is write-only during play."""
    def __init__(self, mode):
        self.circuit = Circuit(mode)
        self.trace = bytearray()

    def record(self, observation, code):
        self.trace.extend(observation.tobytes())
        self.trace.append(code)
        self.trace.append(self.circuit.bits)

    def select_action(self, timestep):
        action = self.circuit.choose(float(timestep.observation[0, 2]))
        self.record(timestep.observation, action)
        return action

    def update(self, timestep, action, new_timestep):
        if new_timestep.last():
            self.circuit.finish(new_timestep.reward)
            self.record(new_timestep.observation, 2 if new_timestep.reward < 0 else 3)
        else:
            assert new_timestep.reward == 0


def summarize(trace, length, episodes):
    stride = 14 * (length + 2)
    assert len(trace) == stride * episodes
    signs = []
    losses = []
    seen = set()
    repeats = 0
    for pos in range(0, len(trace), stride):
        cue, = struct.unpack_from("<f", trace, pos + 8)
        signs.append({-1: "-", 1: "+"}[cue])
        terminal = trace[pos + stride - 2]
        assert terminal in (2, 3)
        if terminal == 2:
            losses.append(len(signs))
            repeats += int(cue in seen)
        seen.add(cue)
    return "".join(signs), dict(
        trace_sha256=sha256(trace).hexdigest(), losses=len(losses),
        first_loss=losses[0] if losses else None, losses_on_repeat=repeats)


def sweep_arm(mode, repo, out):
    root = out / mode
    root.mkdir()
    os.environ["MPLCONFIGDIR"] = str(root / "mpl")
    sys.path.insert(0, str(repo))
    import bsuite
    from bsuite import sweep
    from bsuite.baselines import experiment
    from bsuite.experiments.memory_len import analysis
    from bsuite.logging import csv_load

    assert Path(bsuite.__file__).resolve() == repo / "bsuite/__init__.py"
    assert len(sweep.MEMORY_LEN) == 23
    folder = str(root / "csv")
    rows = []
    histories = set()
    with (root / "load.log").open("w") as log, redirect_stdout(log):
        for name in sweep.MEMORY_LEN:
            env = bsuite.load_and_record_to_csv(name, folder)
            length = sweep.SETTINGS[name]["memory_length"]
            assert env.bsuite_num_episodes == sweep.EPISODES[name] == 10_000
            assert env.observation_spec().shape == (1, 3) and env.action_spec().num_values == 2
            agent = Recorder(mode)
            experiment.run(agent, env, env.bsuite_num_episodes)
            (root / f"{length}.zlib").write_bytes(zlib.compress(agent.trace, level=1))
            signs, row = summarize(agent.trace, length, env.bsuite_num_episodes)
            histories.add(signs)
            rows.append(dict(id=name, length=length, **row))

    df, _ = csv_load.load_bsuite(folder)
    assert set(df.bsuite_id) == set(sweep.MEMORY_LEN)
    for row in rows:
        group = df[df.bsuite_id == row["id"]]
        final, = group[group.episode == 10_000].itertuples()
        assert final.memory_length == row["length"]
        assert final.total_perfect == 10_000 - row["losses"]
        assert final.steps == 10_000 * (row["length"] + 1)
        row.update(steps=int(final.steps), correct=int(final.total_perfect),
                   total_return=int(final.total_return), regret=int(final.total_regret),
                   passed=bool(analysis.score(group)))
    totals = {key: sum(row[key] for row in rows) for key in
              ("steps", "correct", "losses", "losses_on_repeat", "total_return", "regret", "passed")}
    totals["episodes"] = totals["correct"] + totals["losses"]
    totals["prime_ticks"] = len(rows) * len(PRIME.base) if mode in ("given", "erase") else 0
    totals["ticks"] = (totals["steps"] + totals["episodes"]) * TICKS + totals["prime_ticks"]
    totals["score"] = float(analysis.score(df))
    return dict(totals=totals, rows=rows), histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bsuite", type=Path, help="pinned upstream git checkout")
    parser.add_argument("output", type=Path, help="new directory, outside the upstream checkout")
    args = parser.parse_args()
    repo, out = args.bsuite.resolve(), args.output.resolve()
    check(repo)
    out.mkdir(parents=True)
    start = time.perf_counter_ns()
    histories = set()
    data = {"bsuite": REV, "inputs_sha256": sha256((HERE / "inputs.sha256").read_bytes()).hexdigest(),
            "arms": {}}
    with ProcessPoolExecutor(max_workers=len(MODES)) as pool:
        jobs = {mode: pool.submit(sweep_arm, mode, repo, out) for mode in MODES}
        for mode, job in jobs.items():
            arm, signs = job.result()
            histories.update(signs)
            data["arms"][mode] = arm
            print(mode, arm["totals"], flush=True)
    elapsed = time.perf_counter_ns() - start
    check(repo)
    signs, = histories  # One common sequence, checked across all IDs and controls.
    data["signs"] = {"negative": signs.count("-"), "positive": signs.count("+"),
                     "sha256": sha256(signs.encode()).hexdigest()}
    (out / "cues.txt").write_text("".join(signs[i:i+100] + "\n" for i in range(0, len(signs), 100)))
    (out / "results.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print("Shared history:", data["signs"])
    print("Parallel sweep, logging, compression and scoring (ns):", elapsed)


if __name__ == "__main__":
    main()
