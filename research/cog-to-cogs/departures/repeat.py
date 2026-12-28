"""Repeat the frozen host run without keeping an idle socket across cases."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host

PREFIX = "d9e502c6107ceccd76dd6909a4da67c615a29c787ff0ca7cc2f5da2934276821"
FREEZE = "6616c369dbc9bd6840d261c1ee41363b08f33f13537e014b1481b985c79a5dd4"
RECORDS = "f6e77b004b5b8c7811444c9b1125e21bf0cef7e09a4a5d0af57fe5ce3b370ed8"
measure = host.measure


def paired(conn, *args, **kwargs):
    result = measure(conn, *args, **kwargs)
    if kwargs.get("stream"):
        conn.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="DATA")
    parser.add_argument("records", nargs="?", type=Path, default=host.HERE/"host.jsonl")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    prefix = (host.HERE/"interrupted.jsonl").read_bytes()
    assert sha256(prefix).hexdigest() == PREFIX
    freeze = (host.HERE/"freeze.jsonl").read_bytes()
    assert sha256(freeze).hexdigest() == FREEZE
    header = json.loads(freeze)
    rows = host.cases()
    assert header["inputs"] == host.v.e.digest(rows) and header["parent"] == host.v.locked()
    if args.collect:
        assert host.manifest(rows) == header
        host.measure = paired
        host.collect(args.collect, args.records, rows, FREEZE)
    if args.records == host.HERE/"host.jsonl":
        assert sha256(args.records.read_bytes()).hexdigest() == RECORDS
    host.report(args.records, rows, FREEZE)
    # Descriptive only: an ending clock can still contradict earlier text.
    _, *data = map(json.loads, args.records.read_bytes().splitlines())
    for mode in ("plain", "default"):
        times = [host.v.e.CLOCK.findall(row[mode]["text"]) for row in data[:72]]
        last = [values[-1:] == [a] for values, (_, a) in zip(times, rows)]
        print(mode, "last printed clock matched", sum(last), "both orders",
              sum(last[i] and last[i+2] for i in range(0, 72, 3)))
    earlier = list(map(json.loads, prefix.splitlines()))
    assert len(earlier) == 56
    for a, b in zip(earlier, map(json.loads, args.records.read_bytes().splitlines())):
        for row in (a, b):
            for key in ("plain", "default"):
                if key in row:
                    for timing in ("first", "stream", "json"):
                        del row[key][timing]
        assert a == b
    print("PASS: all 55 completed cases match the interrupted run apart from timing")
