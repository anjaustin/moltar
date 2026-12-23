"""Run the official deterministic Deep Sea sweep plus separate paired replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib

HERE = Path(__file__).resolve().parent
REV = "028dede719da6a4872acf87ed13df5ade7dfd98f"
sys.path.insert(0, str(HERE))
from evidence import END, EPISODES, RECORD, compare, select, summarize, totals
from shoal import Fabric, Layout, MODES, pins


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
    """Expose the public one-hot observation and reward pins. No action history input."""
    def __init__(self, size, mode, block=None):
        import numpy as np
        self.nonzero = np.count_nonzero
        self.circuit = Fabric(size, mode)
        self.trace = bytearray()
        self.block = block

    def select_action(self, timestep):
        obs = timestep.observation.view("uint32")
        pixel = int(obs.argmax())
        assert obs.flat[pixel] == 0x3f800000 and self.nonzero(obs) == 1
        flags = pins(timestep.reward, False)
        cut = self.block is not None and len(self.trace) == self.block
        taps = self.circuit.clock(1 << pixel, flags, cut)
        self.trace.extend(RECORD.pack(pixel, timestep.reward or 0., taps))
        return taps & 1

    def update(self, timestep, action, new_timestep):
        if new_timestep.last():
            assert not self.nonzero(new_timestep.observation.view("uint32"))
            taps = self.circuit.clock(0, pins(new_timestep.reward, True))
            self.trace.extend(RECORD.pack(END, new_timestep.reward, taps))


def arm(mode, repo, out):
    root = out / mode
    root.mkdir()
    os.environ["MPLCONFIGDIR"] = str(root / "mpl")
    sys.path.insert(0, str(repo))
    import bsuite
    from bsuite import sweep
    from bsuite.baselines import experiment
    from bsuite.experiments.deep_sea import analysis
    from bsuite.logging import csv_load

    assert Path(bsuite.__file__).resolve() == repo / "bsuite/__init__.py"
    assert len(sweep.DEEP_SEA) == 21
    folder = str(root / "csv")
    rows, pairs = [], []
    with (root / "load.log").open("w") as log, redirect_stdout(log):
        for i, name in enumerate(sweep.DEEP_SEA):
            n = 10 + 2*i
            assert sweep.SETTINGS[name] == dict(size=n, mapping_seed=42)
            env = bsuite.load_and_record_to_csv(name, folder)
            assert env.bsuite_num_episodes == sweep.EPISODES[name] == EPISODES
            assert env.observation_spec().shape == (n, n) and env.action_spec().num_values == 2
            agent = Recorder(n, mode)
            experiment.run(agent, env, EPISODES)
            (root / f"{n}.zlib").write_bytes(zlib.compress(agent.trace, level=1))
            row = summarize(agent.trace, n, mode)
            row["hardware"] = Layout(n, mode).inventory()
            rows.append(row)

            if mode == "linked":
                offset = select(agent.trace, n, row["first_win"])
                if offset is None:
                    pairs.append(dict(size=n, absent=True))
                else:
                    replay = Recorder(n, mode, offset)
                    experiment.run(replay, bsuite.load_from_id(name), row["first_win"]+1)
                    (root / f"{n}-block.zlib").write_bytes(zlib.compress(replay.trace, level=1))
                    pairs.append(compare(agent.trace, replay.trace, n, offset))

    df, _ = csv_load.load_bsuite(folder)
    assert set(df.bsuite_id) == set(sweep.DEEP_SEA)
    crossed = analysis.find_solution(df).set_index("size")
    for row in rows:
        n = row["size"]
        group = df[df["size"] == n]
        final, = group[group.episode == EPISODES].itertuples()
        assert final.steps == n*EPISODES and final.total_bad_episodes == row["failures"]
        assert final.denoised_return == row["wins"]
        solution = crossed.loc[n]
        row["first_logged_solution"] = int(solution.episode) if solution.solved else None
        row["passed"] = bool(analysis.score(group))
    summary = totals(rows)
    summary["score"] = float(analysis.score(df))
    assert summary["passed"]/len(rows) == summary["score"]
    return dict(totals=summary, rows=rows), pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bsuite", type=Path)
    parser.add_argument("output", type=Path, help="new directory outside the bsuite checkout")
    args = parser.parse_args()
    repo, out = args.bsuite.resolve(), args.output.resolve()
    check(repo)
    out.mkdir(parents=True)
    data = dict(bsuite=REV, inputs_sha256=sha256((HERE / "inputs.sha256").read_bytes()).hexdigest(),
                arms={})
    start = time.perf_counter_ns()
    with ProcessPoolExecutor(max_workers=len(MODES)) as pool:
        jobs = {mode: pool.submit(arm, mode, repo, out) for mode in MODES}
        for mode, job in jobs.items():
            result, pairs = job.result()
            data["arms"][mode] = result
            if mode == "linked":
                data["single_message"] = pairs
            print(mode, result["totals"], flush=True)
    elapsed = time.perf_counter_ns() - start
    check(repo)
    (out / "results.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print("Parallel sweeps, pairs, logging, compression and scoring (ns):", elapsed)


if __name__ == "__main__":
    main()
