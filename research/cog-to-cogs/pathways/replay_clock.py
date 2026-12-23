"""Export fixed clock schedules; independently replay the two intact panels in C."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from circuit import G, Net, READ, calibration
from panels import bytes_of

REPEATS = 22  # Replay only: measured maximum 20 changes, then two quiet reads.
GROUPS = 16
LANES = 512


def external():
    """Only the initial fields and teachers vary. All switches start at zero."""
    full = (1 << (LANES*GROUPS))-1
    ports = [0, full, full]  # silent, permanent strobe, one-shot strobe
    prep = {}
    counts = [G.write_counts(0, s) for s in range(LANES)]
    assert all(G.settle_counts(0, c) == s for s, c in enumerate(counts))
    # Set up the independent task through boundary pulses, after the sweep.
    for j in range(3, 6):
        for i in range(7):
            bits = sum(int(c[j] > i) << s for s, c in enumerate(counts))
            prep[5*((j-3)*7+i), G.ports[j]] = len(ports)
            ports.append(sum(bits << (LANES*g) for g in range(GROUPS)))
    labels = []
    for i in range(4):
        labels.append(len(ports))
        ports.append(sum(((1 << LANES)-1) << (LANES*g) for g in range(GROUPS) if g & (1 << i)))
    return ports, prep, labels


def schedule(boards, base, links, more, inputs, repeats, taps):
    """Emit one event per possibly active site/tick. Both exits are always included.

    Each record points to earlier events, never a prior calculation of their values.
    There is no access to the contents of the input planes during compilation.
    """
    east, north = [], []
    for g in boards:
        for i in range(g.size):
            east.append(int(i % g.width != g.width-1))
            north.append(g.width if i+g.width < g.size else 0)
    arrivals = [{} for _ in base]
    for t, u in enumerate(base):
        while u:
            mask = u & -u
            arrivals[t][mask.bit_length()-1] = 1
            u ^= mask
    for (t, i), idx in more.items():
        assert i not in arrivals[t] and idx < inputs
        arrivals[t][i] = idx
    for t, i, u, j in links:
        assert j not in arrivals[u] and t < u
        arrivals[u][j] = (t, i)
    ids, west, south = {}, {}, {}
    rows = array("I")
    for t, drives in enumerate(arrivals):
        horizontal, vertical = {}, {}
        for site in sorted(drives.keys() | west.keys() | south.keys()):
            source = drives.get(site, 0)
            if isinstance(source, tuple):
                source = ids[source]
            index = inputs+len(rows)//4
            ids[t, site] = index
            rows.extend((site, west.get(site, 0), south.get(site, 0), source))
            if east[site]:
                horizontal[site+1] = index
            if north[site]:
                vertical[site+north[site]] = index
        west, south = horizontal, vertical
    assert not west and not south
    return (struct.pack("<III", repeats, len(rows)//4, len(taps)) + rows.tobytes()
            + array("I", (ids[p] for p in taps)).tobytes())


def jobs():
    """Generate seven data-only jobs. No model, observation or comparison files are read."""
    assert sys.byteorder == "little" and array("I").itemsize == 4
    net = Net()
    ports, prep, labels = external()
    p = calibration()
    setup = schedule(p.boards, p.base + (0,)*105, p.links,
                     {(t+len(p.base), i): pin for (t, i), pin in prep.items()},
                     len(ports), 1, [])
    header = struct.pack("<IIIII", 0x3141434d, net.sites, len(ports), GROUPS, 2)
    header += b"".join(col.to_bytes(GROUPS*LANES//8, "little") for col in ports)
    outputs = [net.taps[i] for i in net.actual+net.command+net.possible+net.first]
    assert len(outputs) == 26
    for w in range(-1, 6):
        p = net.frame(max(0, w))
        # Unselected task strobes are still named sources of timed copies.
        launch = {net.taps[i]: j for i, j in zip(net.inputs, labels+[0]*3)}
        launch[len(READ), net.taps[net.inputs[4+int(w >= 0)]][1]] = 2
        body = schedule(p.boards, p.base, p.links, launch, len(ports), REPEATS, outputs)
        yield ("known" if w < 0 else "hidden-"+str(w)), header+setup+body


def digest_stream(data, digest):
    """Read observations only after the native process has exited."""
    assert len(data) == GROUPS*REPEATS*26*64
    it = iter(int.from_bytes(data[i:i+64], "little") for i in range(0, len(data), 64))
    for _ in range(GROUPS):
        rows = []
        for _ in range(REPEATS):
            obs = bytes_of([next(it) for _ in range(4)], LANES)
            moves = bytes_of([next(it) for _ in range(3)], LANES)
            possible = bytes_of([next(it) for _ in range(6)], LANES)
            depths = [next(it) for _ in range(13)]
            levels = []
            for j in range(4):
                levels.append(sum(x for k, x in enumerate(depths, 1) if k & (1 << j)))
            assert sum(depths) == (levels[0] | levels[1] | levels[2] | levels[3])
            rows.append((obs, moves, possible, bytes_of(levels, LANES)))
        for i in range(LANES):
            trial = bytearray()
            resting = None
            for obs, moves, possible, depth in rows:
                assert moves[i] in (0, 1, 2, 4)
                record = bytes((obs[i], moves[i].bit_length(), possible[i], depth[i]))
                if resting is not None:
                    assert record == resting
                else:
                    trial.extend(record)
                    if not moves[i]:
                        resting = record
            assert resting is not None and not rows[-2][1][i]
            digest.update(len(trial).to_bytes(4, "little")+trial)


def replay():
    digests = {key: sha256() for key in ("known", "hidden")}
    with tempfile.TemporaryDirectory(prefix="moltar-clock-") as tmp:
        exe = Path(tmp)/"clock"
        subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                        str(HERE/"clock.c"), "-o", str(exe)], check=True)
        for name, job in jobs():
            raw = subprocess.check_output([exe], input=job, cwd=tmp)
            digest_stream(raw, digests[name.split("-")[0]])
    expected = json.loads((HERE/"results.json").read_bytes())
    for key, digest in digests.items():
        assert digest.hexdigest() == expected["panels"][key]["traces_sha256"]
        print(key, digest.hexdigest())


if __name__ == "__main__":
    if not __debug__:
        sys.exit("assertions required")
    if len(sys.argv) == 1:
        replay()
    elif len(sys.argv) == 3 and sys.argv[1] == "--export":
        folder = Path(sys.argv[2])
        folder.mkdir()
        for name, data in jobs():
            (folder/(name+".bin")).write_bytes(data)
            print(name, len(data), sha256(data).hexdigest())
    else:
        sys.exit("usage: replay_clock.py [--export NEW_DIRECTORY]")
