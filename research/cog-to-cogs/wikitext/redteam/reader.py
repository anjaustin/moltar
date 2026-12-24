"""Separate read-only decoder. No training, prediction or switch modules imported."""
from contextlib import closing
import json
import sqlite3
import struct
import zlib

import pyarrow.parquet as pq

from pins import BASE, data

MODEL = BASE/"full"


def corpus(split):
    table = pq.ParquetFile(data(split))
    return [s.as_py().encode("utf-8") for batch in table.iter_batches(columns=["text"])
            for s in batch.column(0)]


def connect():
    return closing(sqlite3.connect((MODEL/"speaker.sqlite").as_uri()+"?mode=ro&immutable=1", uri=True))


def vocab(db):
    words = [None]
    for i, b in db.execute("select id,spelling from words order by id"):
        assert i == len(words)
        words.append(b)
    assert len(set(words)) == len(words)
    return words


def decode(blob):
    decoder = zlib.decompressobj()
    buf = decoder.decompress(blob)+decoder.flush()
    assert decoder.eof and not decoder.unused_data
    pos, masks = 0, {}
    while pos < len(buf):
        target, width = struct.unpack_from("<II", buf, pos)
        pos += 8
        assert width > 0 and target not in masks
        masks[target] = int.from_bytes(buf[pos:pos+width], "little")
        assert masks[target] and masks[target].bit_length() > 8*(width-1)
        pos += width
    assert pos == len(buf)
    return masks


def rows(db):
    for i, win, counts, direct, transferred in db.execute(
            "select id,best,counts,direct,transfer from rows order by id"):
        yield i, win, list(struct.iter_unpack("<II", counts)), decode(direct), decode(transferred)


def policy():
    raw = json.loads((MODEL/"order.json").read_bytes())
    assert all(flags == [1, 1] for flags in raw.values())
    return set(map(int, raw))
