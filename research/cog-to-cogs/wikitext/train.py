"""Train the language Speaker on all of the official WikiText-2 raw train split."""
from array import array
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import resource
import sqlite3
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bank import Counters, LANGUAGE, Row, pack_masks, pack_words, unpack_masks
from data import DATASET, CONFIG, REVISION, FILES, records
from speaker import Codec


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def sources():
    files = [HERE/name for name in ("train.py", "bank.py", "data.py")]
    files += [LANGUAGE/name for name in ("speaker.py", "gates.py")]
    files.append(LANGUAGE.parent/"generation/pulse.py")
    return {str(p.relative_to(HERE.parent)):sha(p) for p in files}


def index(g, codec, records):
    """Bucket the original transitions by row, retaining their order within each row.

    A prefix checkpoint every 16 inputs bounds host RAM. Replaying the remaining
    0..15 inputs recovers the same retained mask at every addressed transition.
    """
    words, events = {}, [array("I")]
    traces = []
    for doc, text in enumerate(records):
        ids = array("I")
        for w in codec.split(text)[0]:
            if w not in words:
                words[w] = len(events)
                events.append(array("I"))
            ids.append(words[w])
        ids.append(0)
        assert doc < 65536 and len(ids) <= 65536
        last = retained = 0
        checkpoints = []
        for pos, y in enumerate(ids):
            if pos % 16 == 0:
                checkpoints.append(retained)
            events[last].append((doc << 16) | pos)
            if y:
                retained = g.merge(retained, 1 << y)
            last = y
        traces.append((ids, checkpoints))
    return words, events, traces


def learn(g, db, events, traces, high, stats, progress):
    """Run Row.observe, decide and share, freeing support after each row."""
    alike = [0]*len(events)
    opposed = [0]*len(events)
    for key, addresses in enumerate(events):
        r = Row()
        for addr in addresses:
            pos = addr & 65535
            ids, checkpoints = traces[addr >> 16]
            active = checkpoints[pos//16]
            for j in range(pos & ~15, pos):
                active = g.merge(active, 1 << ids[j])
            r.observe(g, ids[pos], active)
        r.decide(g, high, True)
        r.share(g, alike, opposed, high)
        counts = pack_words(i for item in r.counts.items() for i in item)
        db.execute("insert into rows values(?,?,?,?,null)",
                   (key, r.best, counts, pack_masks(r.direct)))
        if any(r.direct.values()):
            db.execute("insert into seen values(?,?)", (key, r.seen.to_bytes((r.seen.bit_length()+7)//8, "little")))
        stats.update(transitions=len(addresses), edges=len(r.counts),
                     branching_rows=int(len(r.counts) > 1),
                     direct_links=sum(x.bit_count() for x in r.direct.values()))
        if key in (0, 99, 999) or (key+1) % 10000 == 0:
            db.commit()
            progress("association", key+1, stats["transitions"])
    db.commit()
    for i in range(len(alike)):
        alike[i] = g.remove(alike[i], opposed[i], high)
        opposed[i] = 0
    return alike


def transfer(g, db, partners, high, stats, progress):
    # An empty direct mask cannot propose a transferred cue. Missing masks
    # denote all-zero banks. Every occupied row runs the original transfer.
    empty = pack_masks({})
    db.execute("update rows set transfer=?", (empty,))
    keys = [k for k, in db.execute("select id from seen order by id")]
    for i, key in enumerate(keys):
        seen, raw = db.execute("select s.mask,r.direct from seen s join rows r using(id) where id=?",
                               (key,)).fetchone()
        r = Row()
        r.seen = int.from_bytes(seen, "little")
        r.direct = unpack_masks(raw)
        r.complete(g, partners, high, len(partners))
        stats["transfer_links"] += sum(x.bit_count() for x in r.transfer.values())
        if any(r.transfer.values()):
            db.execute("update rows set transfer=? where id=?", (pack_masks(r.transfer), key))
        if (i+1) % 5000 == 0:
            db.commit()
            progress("transfer", i+1, len(keys))
    db.commit()


def train(directory, out):
    if not __debug__:
        sys.exit("Run with assertions enabled")
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter_ns()
    def progress(*fields):
        print(*fields, "elapsed_ns", perf_counter_ns()-start, flush=True)
    config = dict(dataset=DATASET, revision=REVISION, config=CONFIG, train=FILES["train"][1],
                  sources=sources(), python=sys.version.split()[0], mode="learn", ports=0)
    (out/"inputs.json").write_text(json.dumps(config, indent=2, sort_keys=True)+"\n")
    texts = records(directory, "train")
    g = Counters()
    codec = Codec(g, "learn", texts, None)
    progress("separator", codec.delimiter.hex())
    vocab, events, traces = index(g, codec, texts)
    stats = Counter(rows=len(texts), bytes=sum(map(len, texts)), vocabulary=len(vocab))
    stats["units"] = sum(len(ids)-1 for ids, _ in traces)
    progress("indexed", dict(stats))
    db = sqlite3.connect(out/"working.sqlite")
    db.executescript("""
        pragma temp_store=file;
        pragma cache_size=-32768;
        create table words(id integer primary key, spelling blob not null);
        create table rows(id integer primary key, best integer, counts blob, direct blob, transfer blob);
        create table meta(key text primary key, value text);
        create temp table seen(id integer primary key, mask blob);
    """)
    db.executemany("insert into words values(?,?)", ((i, w) for w, i in vocab.items()))
    high = (1 << len(events))-1
    partners = learn(g, db, events, traces, high, stats, progress)
    del traces, events
    assert stats["transitions"] == stats["units"] + stats["rows"]
    progress("direct complete", dict(stats))
    transfer(g, db, partners, high, stats, progress)
    assert sources() == config["sources"]
    assert db.execute("select count(*) from rows").fetchone()[0] == len(vocab)+1
    metadata = dict(inputs=config, separator=codec.delimiter.hex(), stats=dict(stats))
    db.executemany("insert into meta values(?,?)", ((k, json.dumps(v, sort_keys=True)) for k,v in metadata.items()))
    db.commit()
    assert db.execute("pragma integrity_check").fetchone() == ("ok",)
    db.close()
    model = out/"speaker.sqlite"
    (out/"working.sqlite").rename(model)
    receipt = dict(**metadata, model_sha256=sha(model), model_bytes=model.stat().st_size,
                   elapsed_ns=perf_counter_ns()-start, peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   platform=sys.platform, gates=g.calls)
    (out/"trained.json").write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("train.py DATASET_DIR NEW_CHECKPOINT_DIR")
    train(Path(sys.argv[1]), Path(sys.argv[2]))
