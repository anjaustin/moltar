"""Train the existing per-row Order policy, using only the same training records."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from load import TrainedSpeaker, order_sources
from bank import unpack_masks
from data import records
from ordered import Order, cell


class Routes:
    """Transpose disjoint one-hot masks into lossless bit planes of local addresses."""
    def __init__(self, direct, transfer, width):
        d, t = unpack_masks(direct), unpack_masks(transfer)
        self.targets = [None, *dict.fromkeys((*d, *t))]
        planes = [0]*(len(self.targets)-1).bit_length()
        occupied = 0
        for i, y in enumerate(self.targets[1:], 1):
            a, b = d.get(y, 0), t.get(y, 0)
            assert not (a & b or occupied & (a | b))
            occupied |= a | b
            for j in range(i.bit_length()):
                if (i >> j) & 1:
                    planes[j] |= a | b
        self.count = occupied.bit_count()
        self.planes = tuple(v.to_bytes((width+7)//8, "little") for v in planes)

    def __len__(self):
        return self.count

    def get(self, x):
        if x < 0:
            return None
        byte, bit = x >> 3, x & 7
        i = 0
        for p in reversed(self.planes):
            i = (i << 1) | ((p[byte] >> bit) & 1)
        return self.targets[i]


class TrainingOrder(Order):
    """Defer a row's store pulses until that row is read.

    No latch affects any other latch. Order.teach consumes the original
    first/last predictions and applies its original vetoes in corpus order.
    """
    def __init__(self, model):
        self.model = model
        self.high = model.outputs
        self.bus = (1 << model.offset.bit_length())-1
        self.by_key = {}
        self.checks = 0
        self.stores = 0
        for k, a, b in model.db.execute("select id,direct,transfer from rows order by id"):
            wires = Routes(a, b, model.offset)
            if wires:
                self.by_key[k] = wires
        self.keys = list(self.by_key)
        self.start(True)
        self.reset()

    def reset(self):
        super().reset()
        self.clock = {}

    def advance(self, x):
        self.current = x
        self.sequence.append(x)

    def pair(self):
        self.checks += 1
        k = self.current
        wires = self.by_key.get(k)
        if not wires:
            return 0, 0
        a = self.first.get(k, 0)
        b = self.last.get(k, 0)
        for x in self.sequence[self.clock.get(k, 0):]:
            y = wires.get(x)
            if y is not None:
                # A multiplexer operates identically on a one-hot value and
                # its encoded address. Reserve 0 for an unoccupied latch.
                new = y+1
                h = self.bus
                f, r = cell("store").run((h if a else 0, h, a, b, new), h)
                assert f == (a or new) and r == new
                a, b = f, r
                self.stores += 1
        self.clock[k] = len(self.sequence)
        self.first[k], self.last[k] = a, b
        if not a:
            return 0, 0
        return 1 << (a-1), 1 << (b-1)


def train(dataset, directory):
    if not __debug__:
        sys.exit("Run with assertions enabled")
    start = perf_counter_ns()
    model = TrainedSpeaker(directory)
    inputs = dict(model_sha256=model.receipt["model_sha256"], sources=order_sources(),
                  train=model.receipt["inputs"]["train"], local=True)
    with (directory/"order-inputs.json").open("x") as f:
        print(json.dumps(inputs, indent=2, sort_keys=True), file=f)
    texts = records(dataset, "train")
    agent = TrainingOrder(model)
    links = sum(map(len, agent.by_key.values()))
    assert links == sum(model.receipt["stats"][k] for k in ("direct_links", "transfer_links"))
    for s in texts:
        agent.teach(s)
    assert agent.checks == model.receipt["stats"]["transitions"]
    assert inputs["sources"] == order_sources()
    data = (json.dumps(agent.policy, sort_keys=True, separators=(",", ":"))+"\n").encode()
    with (directory/"order.json").open("xb") as f:
        f.write(data)
    counts = Counter({name:sum(v == flags for v in agent.policy.values())
                      for flags, name in (((1, 0), "first"), ((0, 1), "last"),
                                          ((1, 1), "both"), ((0, 0), "neither"))})
    info = dict(inputs=inputs, order_sha256=sha256(data).hexdigest(), order_bytes=len(data),
                rows=len(texts), transitions=agent.checks, policies=len(agent.keys), counts=counts,
                stores=agent.stores, witnesses=len(agent.witnesses), elapsed_ns=perf_counter_ns()-start,
                peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, platform=sys.platform)
    with (directory/"order-trained.json").open("x") as f:
        print(json.dumps(info, indent=2, sort_keys=True), file=f)
    model.close()
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("train_order.py DATASET_DIR CHECKPOINT_DIR")
    train(Path(sys.argv[1]), Path(sys.argv[2]))
