"""Answer one local server's sequence of prefix checks. No study metadata."""
import hashlib
import json
import resource
import socket
import struct
import sys
import time

from facts import assess


def check(stream):
    records = []
    while True:
        fields = []
        for _ in range(4):
            size = stream.read(4)
            if not size and not fields:
                return records
            n, = struct.unpack("=I", size)
            if not 0 < n <= 65535:
                raise ValueError("Invalid field length")
            data = stream.read(n)
            if len(data) != n:
                raise EOFError("Truncated verifier input")
            fields.append(data.decode())
        q, a, b, text = fields
        start = time.perf_counter_ns()
        accept = assess(q, [a, b], text)["checked"]
        elapsed = time.perf_counter_ns()-start
        stream.write(b"1" if accept else b"0")
        stream.flush()
        records.append(dict(digests=[hashlib.sha256(x.encode()).hexdigest() for x in fields],
                            accept=accept, assess_ns=elapsed))


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rwb") as stream:
        print("ready", flush=True)
        records = check(stream)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(records=records, cpu_ns=time.process_time_ns(),
                          rss_bytes=rss if sys.platform == "darwin" else rss*1024)))
