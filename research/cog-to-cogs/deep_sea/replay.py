"""Export the literal wiring and replay the linked prefixes in a C11 site clock."""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from bsuite_audit import checked_results, read_trace
from evidence import END, EPISODES, RECORD
from shoal import Layout, pins


def export(layout, trace, cut=None):
    """Serialize only static geometry, ports, probes and exogenous inputs."""
    if cut is not None:
        if type(cut) is not int or not 0 <= cut < len(trace)//RECORD.size:
            raise ValueError("Cut must name a frame in the recording")
        if RECORD.unpack_from(trace, cut*RECORD.size)[0] == END:
            raise ValueError("Terminal frames have no reporting square")
    size = layout.sites
    template = layout.frame(None, 0).check()
    edges = []
    for start, g in template.starts():
        for j in range(g.size):
            edges.append(start+j+g.width if j+g.width < g.size else size)
            edges.append(start+j+1 if (j+1) % g.width else size)
    t, a = layout.action
    taps = [(t*size+a, 1), (t*size+layout.reply[1], 4)]
    for site in range(0, 6*layout.count, 6):
        taps.extend(((size+site+3, 2), ((t+6)*size+site, 8), ((t+8)*size+site+2, 16)))
    data = array("I", (size, layout.ticks, len(layout.links), layout.count+10,
                       len(trace)//RECORD.size))
    assert data.itemsize == 4 and sys.byteorder == "little"
    data.extend(edges)
    for tick, site, later, dest in layout.links:
        data.extend((tick*size+site, later*size+dest))
    data.append(len(taps))
    for tap in taps:
        data.extend(tap)

    def port(drives, base):
        events = []
        for tick, (word, off) in enumerate(zip(drives, base)):
            assert word & off == off
            word ^= off
            while word:
                low = word & -word
                events.append(tick*size+low.bit_length()-1)
                word ^= low
        data.append(len(events))
        data.extend(events)

    port(template.base, (0,)*layout.ticks)
    for flags in range(8):
        port(layout.frame(None, flags).base, template.base)
    for pixel in [None, *range(layout.count)]:
        port(layout.frame(pixel, 0).base, template.base)

    first = True
    for i, (pixel, reward, _) in enumerate(RECORD.iter_unpack(trace)):
        flags = pins(None if first else reward, pixel == END)
        first = pixel == END
        silence = size + 6*pixel + 3 if i == cut else 0xffffffff
        data.extend((silence, 0, 1+flags, 9 if first else 10+pixel))
    return data.tobytes()


def replay(clock, root, pair, linked_digest):
    n = pair["size"]
    layout = Layout(n, "linked")
    frames = (n+1)*pair["horizon"]
    cut = (pair["report_episode"]-1)*(n+1) + pair["sender"][0]
    for suffix, block, count, digest in (("", None, (n+1)*EPISODES, linked_digest),
                                         ("-block", cut, frames, pair["blocked_sha256"])):
        trace = read_trace(root / f"{n}{suffix}.zlib", count*RECORD.size, digest)
        trace = trace[:frames*RECORD.size]
        job = export(layout, trace, block)
        actual = subprocess.check_output([clock], input=job)
        expected = trace[RECORD.size-1::RECORD.size]
        assert len(actual) == frames and actual == expected, (n, suffix)
    return 2*frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    data = checked_results(HERE, args.raw)
    digests = {r["size"]: r["trace_sha256"] for r in data["arms"]["linked"]["rows"]}
    pairs = [x for x in data["single_message"] if not x.get("absent") and
             (not args.sizes or x["size"] in args.sizes)]
    assert pairs and (not args.sizes or len(pairs) == len(args.sizes))
    with tempfile.TemporaryDirectory() as directory:
        clock = Path(directory) / "arrival"
        options = (["-O2", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
                   if args.sanitize else ["-O3"])
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", *options,
                        HERE / "arrival.c", "-o", clock], check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(replay, clock, args.raw / "linked", pair, digests[pair["size"]])
                    for pair in pairs]
            total = sum(job.result() for job in jobs)
    print(len(pairs), "pairs,", total, "literal frames,", total*5, "tap comparisons passed")


if __name__ == "__main__":
    main()
