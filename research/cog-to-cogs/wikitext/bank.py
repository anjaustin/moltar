"""Row store for the existing language circuit. Target 0 is END."""
from array import array
from functools import lru_cache
from pathlib import Path
from struct import pack, unpack_from
import sys
import zlib

HERE = Path(__file__).resolve().parent
LANGUAGE = HERE.parent/"language"
sys.path[:0] = [str(LANGUAGE), str(LANGUAGE/"order")]
from gates import Gates, WIDTH, bits, number
from speaker import Row


class Counters(Gates):
    """Cascade two existing counters, memoizing identical low-word gate inputs."""
    mask = (1 << WIDTH)-1

    @lru_cache(maxsize=1 << WIDTH)
    def word(self, value):
        pins = self.run("inc", *bits(value, WIDTH))
        return number(pins[:-1]), pins[-1]

    def inc(self, value):
        low, carry = self.word(value & self.mask)
        high = value >> WIDTH
        if carry:
            high, overflow = self.word(high)
            if overflow:
                raise OverflowError(value)
        return (high << WIDTH) | low

    def greater(self, a, b):
        if (a >> WIDTH) != (b >> WIDTH):
            return super().greater(a >> WIDTH, b >> WIDTH)
        return super().greater(a & self.mask, b & self.mask)


def pack_words(values):
    words = array("I", values)
    if words.itemsize != 4:
        raise RuntimeError("32-bit words required")
    if sys.byteorder == "big":
        words.byteswap()
    return words.tobytes()


def unpack_words(raw):
    words = array("I")
    words.frombytes(raw)
    if sys.byteorder == "big":
        words.byteswap()
    return words


def pack_masks(bank):
    result = bytearray()
    for target, mask in bank.items():
        if mask:
            width = (mask.bit_length()+7)//8
            result.extend(pack("<II", target, width))
            result.extend(mask.to_bytes(width, "little"))
    return zlib.compress(result, 1)


def unpack_masks(blob):
    raw = memoryview(zlib.decompress(blob))
    pos = 0
    result = {}
    while pos < len(raw):
        target, size = unpack_from("<II", raw, pos)
        pos += 8
        result[target] = int.from_bytes(raw[pos:pos+size], "little")
        pos += size
    if pos != len(raw):
        raise ValueError("Invalid row")
    return result


def decode(best, counts, direct, transfer):
    row = Row()
    row.best = best
    words = iter(unpack_words(counts))
    row.counts = dict(zip(words, words, strict=True))
    row.direct = unpack_masks(direct)
    row.transfer = unpack_masks(transfer)
    row.sensors = dict(last=0, direct=0, transfer=0)
    return row
