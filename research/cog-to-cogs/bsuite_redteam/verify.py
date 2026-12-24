"""Rebuild the one-bit fault histories with arithmetic, without bsuite or switches."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from struct import Struct, pack
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bsuite_audit import checked_results, manifest, read_trace

FRAME = Struct("<HdB")
INPUTS = "7cfe1466051a97782301a980f98c483398ce18f2c11438e861d7cebcd60a20c0"
spec = spec_from_file_location("chain_counts", HERE.parent / "memory_len/recount.py")
chain_counts = module_from_spec(spec)
spec.loader.exec_module(chain_counts)


def check_lock(filename, expected):
    lock = (HERE / filename).read_bytes()
    assert sha256(lock).hexdigest() == expected, filename
    for line in lock.decode().splitlines():
        value, name = line.split("  ")
        assert sha256((HERE / name).read_bytes()).hexdigest() == value, name


def digest(trace, directory, filename):
    expected = sha256(trace).hexdigest()
    if directory is not None:
        assert read_trace(directory / filename, len(trace), expected) == trace
    return expected


def inventory(root, files, logs=(), siblings=()):
    """Check the whole study directories. Optional loader logs are not evidence."""
    paths = set()
    studies = ("memory_len", "deep_sea")
    allowed = set(studies).union(siblings)
    for path in root.iterdir():
        if path.name == "SHA256SUMS":
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected manifest: {path}")
        elif path.name not in allowed or path.is_symlink() or not path.is_dir():
            raise ValueError(f"Unexpected entry: {path}")
    for directory in studies:
        folder = root / directory
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Expected a study directory: {folder}")
        for path in folder.iterdir():
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected entry: {path}")
            paths.add(path.relative_to(root))
    if not files <= paths <= files.union(logs):
        raise ValueError(f"Evidence files differ: {sorted((paths ^ files) - set(logs))[:5]}")
    sums = root / "SHA256SUMS"
    if sums.exists() and sums.read_bytes() != manifest(root, files):
        raise ValueError("Local evidence manifest disagrees with its files")


def memory_len(baseline, directory):
    signs = "".join((HERE.parent / "memory_len/cues.txt").read_text().split())[:16]
    cases = []
    for row in baseline["arms"]["learn"]["rows"]:
        length = row["length"]
        for target in "+-":
            episode = next(k for k, s in enumerate(signs, 1)
                           if s == target and len(set(signs[:k-1])) == 2)
            trace = bytearray()
            outcomes = []
            bits = 0
            for k, sign in enumerate(signs, 1):
                for step in range(length+1):
                    cue = (1 if sign == "+" else -1) if step < 2 else 0
                    bits, action = chain_counts.count(bits, "learn", cue)
                    trace.extend(pack("<fffBB", 1-max(0, step-1)/length, 0, cue, action, bits))
                actual = 1 if action == int(sign == "+") else -1
                outcomes.append(actual)
                delivered = -actual if k == episode else actual
                bits, _ = chain_counts.count(bits, "learn", 0, delivered)
                trace.extend(pack("<fffBB", 0, 0, 0, 3 if delivered > 0 else 2, bits))
            assert bits & 0x65 == 1 << 5  # Correct replies, no surviving cue.
            cases.append(dict(length=length, sign=target, fault=episode, actual=outcomes,
                              trace=digest(trace, directory, f"{length}-{episode}.zlib")))
    return cases


def episode(n, mapping, memory, omit=None, redirect=None, tentative=None):
    """0/1 are open exits, 2 means closed. Update the preceding location."""
    trace = bytearray()
    col, reward = 0, 0.
    previous = None
    for step in range(n+1):
        end = step == n
        pixel = 65535 if end else step*n+col
        query = redirect[1] if redirect and step == redirect[0] else pixel
        report = not end and memory[query] == 2
        reply = (reward <= 0) if end else (report and step != omit)
        action = int(not end and memory[pixel] == 1)
        eligible = reply
        if tentative is not None and previous is not None:
            eligible = reply and tentative[previous]
            tentative[previous] = int(reply and not tentative[previous])
        change = eligible and previous is not None and memory[previous] != 2
        if change:
            memory[previous] += 1
        close = change and memory[previous] == 2
        code = action+2*report+4*reply+8*change+16*close
        trace.extend(FRAME.pack(pixel, reward, code))
        if not end:
            previous = pixel
            if action == mapping[pixel]:
                reward = int(col == n-1) - .01/n
                col += 1
            else:
                reward = 0.
                col = max(0, col-1)
    return trace, int(reward > 0)


def deep_sea(baseline, directory):
    buttons = bytes(map(int, "".join((HERE.parent / "deep_sea/mapping.txt").read_text().split())))
    cases = []
    width = FRAME.size
    for row in baseline["arms"]["linked"]["rows"]:
        n, win = row["size"], row["first_win"]
        stride = width*(n+1)
        history = bytearray()
        memory = bytearray(n*n)
        changes, visits = {}, {}
        for k in range(1, win):
            before = memory.copy()
            chunk, won = episode(n, buttons, memory)
            assert not won
            for step, (pixel, _, _) in enumerate(FRAME.iter_unpack(chunk)):
                if step < n and pixel == step*(n+1):
                    visits.setdefault(step, k)
                    if step < n-1 and before[pixel] == 0 and memory[pixel] == 1:
                        assert step not in changes
                        changes[step] = k, before, FRAME.unpack_from(chunk, (step+1)*width)[0]
            history.extend(chunk)
        trained = memory.copy()
        winner, won = episode(n, buttons, memory)
        assert won and memory == trained
        assert sha256(history + winner*(10001-win)).hexdigest() == row["trace_sha256"]

        for step, (k, prior, sender) in changes.items():
            # The endpoint is chosen by the clean history, before either fault.
            receiver = step*(n+1)
            assert prior[sender] == 2
            prefix = (k-1)*stride
            at = prefix+(step+1)*width
            cut = history[:prefix]
            outcomes = []
            for t in range(k, win+2):
                chunk, won = episode(n, buttons, prior, omit=step+1 if t == k else None)
                cut.extend(chunk)
                if won:
                    outcomes.append(t)
            clean = history+winner*2
            revisit = at+stride-width
            assert clean[:at+width-1] == cut[:at+width-1]
            assert clean[at+width-1] ^ cut[at+width-1] == 12
            assert clean[at+width:revisit+width-1] == cut[at+width:revisit+width-1]
            assert FRAME.unpack_from(cut, revisit)[0] == receiver
            case = f"{n}-{step}"
            diff = dict(size=n, report_episode=k, sender=list(divmod(sender, n)),
                        receiver=[step, step], same_inputs=True, next_episode=k+1,
                        linked_button=clean[revisit+width-1] & 1,
                        blocked_button=cut[revisit+width-1] & 1, linked_first=win,
                        blocked_first=outcomes[0] if outcomes else None,
                        linked_wins=2, blocked_wins=len(outcomes), horizon=win+1,
                        prefix_sha256=sha256(clean[:at]).hexdigest(),
                        blocked_sha256=digest(cut, directory, f"{case}-cut.zlib"))

            # The rival probe is a real closed source from the same row.
            state = trained.copy()
            assert state[sender] == 2 and sender//n == step+1
            assert state[receiver] == buttons[receiver] == 1
            tail, wins = bytearray(), []
            for t in range(12):
                probe = (step+1, sender) if t == 0 else None
                chunk, won = episode(n, buttons, state, redirect=probe)
                tail.extend(chunk)
                wins.append(won)
            fault = (step+2)*width-1
            assert tail[:fault] == winner[:fault] and tail[fault] ^ winner[fault] == 30
            assert state[receiver] == 2
            wrong = digest(history+tail, directory, f"{case}-wrong.zlib")
            cases.append(dict(size=n, step=step, first_visit=visits[step] == k, cut=diff,
                              wrong_wins=wins, wrong_taps=tail[fault], wrong_sha256=wrong,
                              changes=sum(bool(c & 8) for c in tail[width-1::width])))
    return cases


def verify(raw=None):
    check_lock("inputs.sha256", INPUTS)
    results, files, logs = {}, set(), set()
    for rebuild in (memory_len, deep_sea):
        study = rebuild.__name__
        directory = raw / study if raw is not None else None
        filename = f"{study}.json"
        baseline = checked_results(HERE.parent / study)
        cases = rebuild(baseline, directory)
        doc = dict(inputs_sha256=INPUTS, cases=cases)
        encoded = (json.dumps(doc, sort_keys=True, indent=2)+"\n").encode()
        assert (HERE / filename).read_bytes() == encoded, study
        if directory is not None:
            assert (directory / filename).read_bytes() == encoded
            files.add(Path(study, filename))
            if study == "memory_len":
                files.update(Path(study, f"{c['length']}-{c['fault']}.zlib") for c in cases)
            else:
                files.update(Path(study, f"{c['size']}-{c['step']}-{arm}.zlib")
                             for c in cases for arm in ("cut", "wrong"))
            mode = "learn" if study == "memory_len" else "linked"
            logs.update(Path(study, f"{i}.log")
                        for i in range(len(baseline["arms"][mode]["rows"])))
        if study == "deep_sea":
            assert [x["cut"] for x in cases if not x["first_visit"]] == baseline["single_message"]
        results[study] = cases
    if raw is not None:
        # Only these two separately locked recordings share the first run's root.
        inventory(raw, files, logs, siblings=("confirmed", "confirmed_memory_len"))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?")
    for name, cases in verify(parser.parse_args().raw).items():
        print(name, len(cases), "cases reconstructed")
