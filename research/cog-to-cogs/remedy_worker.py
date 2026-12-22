"""One complete first turn, over an inherited local socket. No study inputs."""
import hashlib
import json
import socket
import struct
import sys
import time

from grounding import resolve


def read_fields(stream):
    fields = []
    for _ in range(4):
        size, = struct.unpack("=I", stream.read(4))
        if not 0 < size <= 65535:
            raise ValueError("Invalid field size")
        data = stream.read(size)
        if len(data) != size or b"\x00" in data:
            raise ValueError("Invalid field")
        fields.append(data.decode())
    return fields


def run(stream):
    fields = read_fields(stream)
    question, a, b, draft = fields
    start = time.perf_counter_ns()
    action, answer = resolve(question, [a, b], draft)
    elapsed = time.perf_counter_ns() - start
    data = answer.encode()
    if not 0 < len(data) <= 65535 or b"\x00" in data:
        raise ValueError("Invalid answer")
    message = {"keep": b"K", "repair": b"R", "defer": b"D"}[action]
    if action == "repair":
        message += struct.pack("=I", len(data)) + data
    stream.write(message)
    stream.flush()
    return dict(action=action, resolve_ns=elapsed,
                inputs=[hashlib.sha256(s.encode()).hexdigest() for s in fields],
                output=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rwb") as stream:
        sock.settimeout(90)
        print("ready", flush=True)
        print(json.dumps(run(stream)))
