"""Synthetic cellular workload, sealed predictions and offline Moto replay.

No device operations here. The first 18 inputs form a chain. Every new field
is obtained from the preceding raw loop 66, with only fixed wiring, open
edges and scheduled input launches between frames.
"""

import argparse
import hashlib
import importlib
import json
import lzma
from collections import Counter
from itertools import product
from pathlib import Path

from fabric import gate
from learn import learn, lessons, readout, record, simulate
from model_replay import FILTERS, MIX, expected_maps, net, unpack

# model_replay puts the original build-pinned AIE tools on the path.
devonn = importlib.import_module("devonn")
HERE = Path(__file__).resolve().parent
DATA = HERE / "physical"
WORDS = (2, 24, 8, 30, 13, 3, 9, 137, 0, 88, 1, 193, 22, 67, 64, 129)
QUERIES = (3, 6, 9, 12)
CLIENT = "f3df99918b3c4fcb3c4809999ecf0dae22838a4c3a11981579fa82517999a3bd"
SOURCE = "2342fc8a4e971cbd01f52fbc7d6467491752462b9bfd1f26a34795a4b70ce429"
PLAN = "23766cf8a9c2cb76759812fc3a4315a2e3a83c12830c0cbb16a5fe10d0d67d9f"
CASES = (*[f"tick-{t:02d}" for t in range(18)], "remove-east", "repeat")
IRQ = ("irq_handler_entry irq=120 name=aie", "irq_handler_exit irq=120 ret=handled")
sha = devonn.digest


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(x, y):
    return (89-y)*120+x


def tile(x, y, w, h):
    return tuple(index(x+i, y+j) for j in range(h) for i in range(w))


def student(x, y):
    points = []
    for i in range(4):
        u = x+7*i
        points.extend((*tile(u, y, 1, 2), index(u+2, y), *tile(u+4, y, 2, 1)))
    for i in range(3):
        points.extend(tile(x+28+3*i, y, 2, 2))
    return tuple(points)


def students():
    for i, (target, query) in enumerate(product(range(16), QUERIES)):
        yield student(37*(i % 3), 3*(i//3)), lessons(target, query)
    # Same exemplars as target zero. Flip only the second label, then
    # withhold both labels. Query 3 is unseen in all three machines.
    yield student(37, 63), ((5, 0), (10, 1), (3, None))
    yield student(74, 63), ((5, None), (10, None), (3, None))


def contexts():
    for i in range(64):
        k = index(1+3*(i % 40), 79+3*(i//40))
        yield i, k


def first():
    p, b = bytearray(net.N), bytearray(net.N)
    # Dense deterministic background above the circuits. Pulses can only
    # travel north/east. The empty row y=77 isolates the two regions.
    values = hashlib.shake_256(b"moltar/fdvt/cellular/v1").digest(2880)
    p[:1440] = bytes(v & 1 for v in values[:1440])
    b[:1440] = bytes(v & 1 for v in values[1440:])
    for case, k in contexts():
        for j, dest in enumerate((k, k-1, k+120)):
            p[dest] = (case >> (2*j)) & 1
            b[dest] = (case >> (2*j+1)) & 1
    return p, b


class Chain:
    @staticmethod
    def encode(name, pixels):
        return net.encode(pixels, MIX, weights(name))

    def __init__(self):
        self.students = list(students())
        self.gates = [(tile(4*(i % 30), 66+4*(i//30), 3, 3), i//4, i % 4)
                      for i in range(64)]
        self.base = [[] for _ in range(18)]
        self.links = [[] for _ in self.base]
        self.p, self.b = first()
        self.keep = set(range(1440))
        for spots, history in self.students:
            program = learn(4, history)
            self.keep.update(spots)
            for t, mask in enumerate(program.base):
                self.base[t].extend(k for j, k in enumerate(spots) if (mask >> j) & 1)
            for t, j, u, i in program.links:
                self.links[u].append((t, spots[j], spots[i]))
        for spots, op, ab in self.gates:
            self.keep.update(spots)
            for j, k in enumerate(spots):
                self.b[k] = (WORDS[op] >> j) & 1
            for t, mask in enumerate(gate(ab & 1, ab >> 1).inputs):
                self.base[t].extend(k for j, k in enumerate(spots) if (mask >> j) & 1)
        require(len(self.keep) == 1440+66*32+64*9, "overlapping boards")
        self.activity, self.states, self.outputs = [], [], []

    def inputs(self, name):
        if name in ("repeat", "remove-east"):
            return self.activity[0]+self.states[0]
        t = len(self.activity)
        require(name == CASES[t], "out-of-order frame")
        p = self.p.copy()
        for k in self.base[t]:
            require(not p[k], "occupied input")
            p[k] = 1
        for when, src, dest in self.links[t]:
            require(not p[dest], "occupied link")
            p[dest] = self.activity[when][src]
        return bytes(p+self.b)

    def accept(self, name, pixels, raw):
        require(len(raw) == 16*net.N, "wrong map length")
        self.outputs.append(raw)
        if name in ("repeat", "remove-east"):
            return
        self.activity.append(pixels[:net.N])
        self.states.append(pixels[net.N:])
        self.p, self.b = bytearray(raw[::16]), bytearray(raw[1::16])
        require(max(self.p) <= 1 and max(self.b) <= 1, "nonbinary readback")
        for i in range(net.N):
            if i not in self.keep:
                self.p[i] = 0

    def score(self):
        require(len(self.outputs) == len(CASES), "incomplete chain")
        total = Counter()
        for spots, op, ab in self.gates:
            require(self.activity[6][spots[8]] == ((op >> ab) & 1), "gate answer")
            require(unpack(self.b, spots) == WORDS[op] and not unpack(self.p, spots), "gate endpoint")
            total["gates"] += 1
        for case, k in contexts():
            p, b, w, u, s, v = [(case >> i) & 1 for i in range(6)]
            require(self.outputs[0][16*k:16*k+2] == bytes([(w & u) | (s & (1-v)), p ^ b]),
                    "local context")
            total["contexts"] += 1
        states = [*self.states, self.b]
        for i, (spots, history) in enumerate(self.students):
            ref = simulate(learn(4, history))
            for t, step in enumerate(ref):
                require(unpack(self.activity[t], spots) == step.active, "learner activity")
                require(unpack(states[t+1], spots) == step.bits, "learner switches")
                require(unpack(self.outputs[t][::16], spots) == step.pending, "learner propagation")
                old, new = (record(4, unpack(state, spots)) for state in states[t:t+2])
                require(not (old & ~new), "reactivated frozen record")
                if i < 64:
                    total["record_writes"] += sum(((old ^ new) >> k) & 1 for k in range(4))
                    total["frozen_bit_ticks"] += sum((old >> k) & 1 for k in range(4))
            query = history[-1][0]
            answer = self.activity[17][spots[-1]]
            require(answer == readout(4, 3, ref)[-1], "learner output")
            mask = record(4, unpack(self.b, spots))
            if i < 64:
                require(query not in (history[0][0], history[1][0]), "training overlap")
                require(mask == (15 ^ (i//4)) and answer == int(bool(query & (i//4))), "held-out error")
                total["held_out"] += 1
                total["positives"] += answer
            else:
                require((mask, answer) == ((5, 1) if i == 64 else (0, 1)), "bad label control")
                total["controls"] += 1
        before, cut, repeat = self.outputs[0], self.outputs[-2], self.outputs[-1]
        require(before == repeat, "repeat differs")
        for i, (a, b) in enumerate(zip(before, cut)):
            if a != b:
                require(i % 16 == 0 and (a, b) == (1, 0), "nonlocal intervention")
                total["east_removed"] += 1
        require(total["east_removed"] > 0, "inert intervention")
        return dict(total)


def weights(name):
    filters = FILTERS.copy()
    if name == "remove-east":
        filters[3] = 0
    return filters


def predict(name, pixels, factory=None):
    row, body = predict_maps(pixels, MIX, weights(name), factory)
    if name != "remove-east":
        expected = b"".join(expected_maps(pixels[:net.N], pixels[net.N:]).values())
        require(body.endswith(expected), "binary scatter mismatch")
    return row, body


def predict_maps(pixels, mix, filters, factory):
    logical, yuyv, patch = net.encode(pixels, mix, filters)
    maps = net.reference(pixels, mix, filters)
    body = b"".join(dict(devonn.pyramid(yuyv)).values())+b"".join(maps.values())
    row = {"wire": sha(pixels+logical), "frame": sha(yuyv), "patch": sha(patch),
           "body": sha(body), "features": sha(maps["loop66"])}
    if factory is not None:
        import challenge
        import numpy as np
        x = np.frombuffer(pixels, "u1").reshape(2, 90, 120).transpose(1, 2, 0).astype("i8")
        m = np.array(mix).reshape(8, 2)
        w = np.array(filters).reshape(16, 8, 3, 3)
        require(challenge.wire(x, m, w) == pixels+logical, "wire encoding")
        require(challenge.coefficients(m, w) == patch, "port packing")
        require(challenge.predict(x, m, w) == (yuyv, body), "matrix model mismatch")
        row["kernel"] = sha(factory[:326400]+patch+factory[331552:])
    return row, body


def predictions(elf):
    from verify_tables import emulate
    factory = emulate(elf)
    chain = Chain()
    rows = {}
    for name in CASES:
        x = chain.inputs(name)
        rows[name], raw = predict(name, x, factory)
        if name in ("tick-00", "remove-east"):
            _, frame, patch = net.encode(x, MIX, weights(name))
            require(emulate(elf, yuyv=frame, patch=patch) == factory, "mock completion")
        chain.accept(name, x, raw[-16*net.N:])
    return {"client": CLIENT, "source": SOURCE, "frames": rows, "score": chain.score()}


def serialized(obj):
    return (json.dumps(obj, sort_keys=True, indent=2)+"\n").encode()


def check_trace(events, job):
    """Check a private trace, allowing extra scheduler switches and any IRQ CPU."""
    require(events and events[0][3] == "marker", "missing marker")
    pid = events[0][2]
    require(pid.isdigit() and (job is None or pid == str(job["pid"])), "wrong marker PID")
    running, active, last = True, None, events[0][0]
    handler, sleeping = None, False
    cmds, irq = [], []
    for t, cpu, actor, message in events[1:]:
        require(t >= last and 0 <= cpu < 8, "invalid trace time or CPU")
        last = t
        if message in IRQ:
            require(actor == "-" and job and job["submitted_ns"] <= t*1000 <= job["done_ns"],
                    "IRQ outside native interval")
            if message == IRQ[0]:
                require(not irq and active == "c0104e09" and sleeping and not running,
                        "IRQ entry outside sleeping enqueue")
                handler = cpu
            else:
                # A waiter on another core can resume during the IRQ epilogue.
                require(irq == [IRQ[0]] and cpu == handler and "c0104e0c" not in cmds,
                        "unmatched or late IRQ exit")
            irq.append(message)
            continue
        require(actor == pid, "wrong actor")
        if message.startswith("out "):
            require(running, "repeated switch out")
            running = False
            sleeping = message == "out D"
        elif message == "in":
            require(not running, "repeated switch in")
            running = True
        elif message.startswith("sys_enter 29 "):
            require(running and active is None, "nested ioctl")
            active = message.split()[3]
            if (int(active, 16) >> 8) & 255 == 0x4e:
                cmds.append(active)
        else:
            require(message == "sys_exit 29 0" and active and running, "unexpected ioctl result")
            active = None
    require(active is None and events[-1][3] in ("out X", "out Z"), "incomplete trace")
    require(cmds == ["4e00"]+([] if job is None else ["c0104e09", "40204e05", "c0104e0c"]),
            "unexpected detector commands")
    require(irq == ([] if job is None else list(IRQ)), "unexpected interrupts")


def validate(meta, response, name, row, chain):
    require(meta["name"] == name and meta["capture"] == sha(response), "wrong response")
    require(meta["written"] == len(meta["events"]), "lost events")
    before, after = meta["irq"]
    if row is None:
        require(response == b'{"setup":true,"released":true}\n' and before == after, "setup failed")
        check_trace(meta["events"], None)
        return None
    x = chain.inputs(name)
    logical, yuyv, patch = chain.encode(name, x)
    require(sha(x+logical) == row["wire"] and sha(yuyv) == row["frame"] and sha(patch) == row["patch"],
            "changed inputs")
    job, maps = devonn.decode(response, meta["request"], yuyv, patch)
    require((job["irq_before"], job["irq_after"]) == (before, after), "outer IRQ mismatch")
    require(job["native_kernel_sha256"] == row["kernel"] and job["readback_sha256"] == row["body"]
            and sha(maps["loop66"]) == row["features"], "failed frozen prediction")
    check_trace(meta["events"], job)
    chain.accept(name, x, maps["loop66"])
    return job


def replay(directory, *, digest=PLAN, cases=CASES, network=Chain, predictor=predict):
    raw_plan = (directory / "predictions.json").read_bytes()
    require(sha(raw_plan) == digest, "unrecognized prediction set")
    plan = json.loads(raw_plan)
    require((plan["client"], plan["source"]) == (CLIENT, SOURCE), "unknown executable")
    chain = network()
    last = initial = None
    requests = set()
    events = size = last_time = 0
    for name in ("before", *cases, "after"):
        raw = lzma.decompress((directory / (name+".xz")).read_bytes())
        line, response = raw.split(b"\n", 1)
        meta = json.loads(line)
        require(meta["plan"] == sha(raw_plan), "wrong plan")
        if last is None:
            initial = meta["irq"][0]
        else:
            require(meta["irq"][0] == last, "IRQ discontinuity")
        last = meta["irq"][1]
        require(meta["events"][0][0] > last_time, "overlapping runs")
        last_time = meta["events"][-1][0]
        events += meta["written"]
        if name in cases:
            row = plan["frames"][name]
            predicted, body = predictor(name, chain.inputs(name))
            require(all(row[k] == v for k, v in predicted.items()), "altered prediction")
            require(response.partition(b"\n")[2] == body, "wrong payload")
            size += len(body)
            require(meta["request"] not in requests, "repeated request")
            requests.add(meta["request"])
        else:
            row = None
        validate(meta, response, name, row, chain)
    require(chain.score() == plan["score"], "wrong final score")
    print(f"{len(requests)} frames, {events} trace events, IRQ {initial}->{last}, {size} verified bytes")
    print(chain.score())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", type=Path, help="matched ELF; create predictions, no device contact")
    parser.add_argument("--directory", type=Path, default=DATA)
    args = parser.parse_args()
    if args.predict:
        data = predictions(args.predict)
        args.directory.mkdir(exist_ok=True)
        with (args.directory / "predictions.json").open("xb") as out:
            out.write(serialized(data))
        print(data["score"], sha(serialized(data)))
    else:
        replay(args.directory)
