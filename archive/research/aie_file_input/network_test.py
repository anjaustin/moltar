"""Run two programmable convolution stages on two independent 7-bit planes."""

import argparse
import json
import os
import struct
import subprocess
import sys
import uuid
from pathlib import Path

from devonn import BUILD, H, W, digest
from devonn_adapter import pack_ports, submit
from filter_reference import HEIGHT, WIDTH

N = WIDTH * HEIGHT
MIX_COUNT = 8 * 2
FILTER_COUNT = 16 * 8 * 9


def pattern():
    a = bytes((x + 7*y) % 128 for y in range(HEIGHT) for x in range(WIDTH))
    b = bytes((47*y + 17*x + x*y + x//7 + y//11) % 128 for y in range(HEIGHT) for x in range(WIDTH))
    return a + b


def image_pair(paths):
    from file_test import prepare_pixels
    from PIL import Image

    pixels = bytearray()
    for path in paths:
        rgb = prepare_pixels(path, (WIDTH, HEIGHT))
        gray = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb).convert("L")
        pixels.extend(v // 2 for v in gray.tobytes())
    return bytes(pixels)


def default_weights():
    """A, B, directional differences, mean, sum, two gains, then change filters."""
    mix = (16, 0, 0, 16, 16, -16, -16, 16, 8, 8, 16, 16, 1, 0, 0, 15)
    filters = [0] * FILTER_COUNT

    def kernel(out, hidden, taps):
        start = (8*out + hidden) * 9
        filters[start:start+9] = taps

    center = (0, 0, 0, 0, 16, 0, 0, 0, 0)
    blur = (1, 2, 1, 2, 4, 2, 1, 2, 1)
    dx = (-2, 0, 2, -4, 0, 4, -2, 0, 2)
    dy = (-2, -4, -2, 0, 0, 0, 2, 4, 2)
    for h in range(8):
        kernel(h, h, center)
    # Rectify both differences *before* combining or blurring them.
    for h in (2, 3):
        kernel(8, h, center)
        kernel(9, h, blur)
        kernel(h + 8, h, blur)
        for c, taps in ((12, dx), (14, dy)):
            kernel(c, h, taps)
            kernel(c + 1, h, tuple(-w for w in taps))
    return mix, tuple(filters)


def encode(pixels, mix, filters):
    if len(pixels) != 2*N or max(pixels) > 127:
        raise ValueError("expected two consecutive 120x90 planes with values 0..127")
    if len(mix) != MIX_COUNT or len(filters) != FILTER_COUNT:
        raise ValueError("expected 8x2 pointwise and 16x8x3x3 spatial coefficients")
    if any(type(v) is not int or abs(v) > 16 for row in (mix, filters) for v in row):
        raise ValueError("coefficients must be integers in [-16,16]")
    if any(sum(map(abs, filters[j:j+72])) > 32 for j in range(0, FILTER_COUNT, 72)):
        raise ValueError("spatial absolute sum exceeds 32 per output")
    source = bytearray([128]) * (2 * W * H)
    for index, value in enumerate(pixels):
        plane, i = divmod(index, N)
        y, x = divmod(i, WIDTH)
        j = ((4*y + plane) * W + 4*x) * 2
        source[j] += 4 * (value // 4)
        source[j+2] += 4 * (value % 4)
    # Row-major logical streams: input, output, tap. Each hidden value gets
    # two identical native channels to represent a center coefficient of +16.
    first = bytearray(3*16*9)
    second = bytearray(16*16*9)
    third = bytearray(16*16*9)
    for i, gain in enumerate((96, 96, 64)):
        for o, tap in enumerate([4]*6 + [5]*2 + [7]*6 + [8]*2):
            first[(i*16 + o)*9 + tap] = gain
    for i in range(16):
        for o in range(16):
            gain = (6, 6, 6, 6, 4, 4, 4, 4)[i % 8]
            base = 9 * (16*i + o)
            second[base+4] = (gain * mix[2*(o//2) + i//8]) & 255
            start = 9 * (8*o + i//2)
            third[base:base+9] = bytes((4*w) & 255 for w in filters[start:start+9])
    packed = b"".join(pack_ports(layer) for layer in (first, second, third))
    logical = struct.pack("16b1152b", *mix, *filters)
    return logical, bytes(source), packed


def quantize(acc):
    return min(127, max(0, (acc + 8) // 16))


def reference(pixels, mix, filters):
    """Predict all three HWC maps independently of the device's packing and routing."""
    a, b = pixels[:N], pixels[N:]
    first = bytearray(N * 4 * 16)
    for i, (x, y) in enumerate(zip(a, b)):
        row, col = divmod(i, WIDTH)
        start = 16 * (row*4*WIDTH + col*2)
        first[start:start+16] = bytes([x//4]*6 + [x%4]*2 + [y//4]*6 + [y%4]*2)

    hidden = bytearray(N*16)
    padded = []
    pitch = WIDTH + 2
    for h in range(8):
        u, v = mix[2*h:2*h+2]
        plane = bytes(quantize(u*x + v*y) for x, y in zip(a, b))
        hidden[2*h::16] = hidden[2*h+1::16] = plane
        border = bytearray(pitch * (HEIGHT + 2))
        for y in range(HEIGHT):
            j = (y+1)*pitch + 1
            border[j:j+WIDTH] = plane[y*WIDTH:(y+1)*WIDTH]
        padded.append(border)

    output = bytearray(N*16)
    for c in range(16):
        active = []
        for j, w in enumerate(filters[72*c:72*(c+1)]):
            if w:
                h, tap = divmod(j, 9)
                dy, dx = divmod(tap, 3)
                active.append((padded[h], dy*pitch + dx, w))
        for y in range(HEIGHT):
            for x in range(WIDTH):
                pos = y*pitch + x
                acc = sum(plane[pos+offset]*w for plane, offset, w in active)
                output[(y*WIDTH+x)*16+c] = quantize(acc)
    return {"loop64": bytes(first), "loop65": bytes(hidden), "loop66": bytes(output)}


def run_network(binary, pixels, mix, filters, dump=None):
    logical, source, packed = encode(pixels, mix, filters)
    job, _, maps = submit(binary, uuid.uuid4().hex, "network", pixels + logical, source, packed, 12, dump)
    for name, expected in reference(pixels, mix, filters).items():
        actual = maps[name]
        if actual != expected:
            i = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
            y, x = divmod(i // 16, WIDTH * (2 if name == "loop64" else 1))
            raise ValueError(f"{name} ({x},{y}) channel {i%16}: expected {expected[i]}, got {actual[i]}")
    report = {
        "status": "network_checked", "target_build": BUILD, "native": job,
        "input_sha256": digest(pixels), "weights_sha256": digest(logical),
        "mix_sha256": digest(logical[:MIX_COUNT]), "filters_sha256": digest(logical[MIX_COUNT:]),
        "shape_hwc": [HEIGHT, WIDTH, 16], "exact_bytes": len(maps["loop66"]),
    }
    return report, maps["loop66"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=os.environ.get("DEVONN_CLIENT"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="two consecutive 120x90 byte planes, values 0..127")
    inputs.add_argument("--images", type=Path, nargs=2, metavar=("A", "B"), help="two saved PNG/JPEG images")
    parser.add_argument("--mix", type=Path, help="8x2 signed bytes")
    parser.add_argument("--filters", type=Path, help="16x8x3x3 signed bytes")
    parser.add_argument("--output", type=Path, help="write verified 90x120x16 native HWC bytes")
    args = parser.parse_args()
    if not args.binary:
        parser.error("set DEVONN_CLIENT or provide --binary")
    if args.output and args.output.exists():
        parser.error("--output must be a new file")
    if args.input:
        pixels = args.input.read_bytes()
    elif args.images:
        pixels = image_pair(args.images)
    else:
        pixels = pattern()
    mix, filters = default_weights()
    if args.mix:
        mix = struct.unpack("16b", args.mix.read_bytes())
    if args.filters:
        filters = struct.unpack("1152b", args.filters.read_bytes())
    dump = Path(os.environ["DEVONN_DUMP"]) if "DEVONN_DUMP" in os.environ else None
    report, data = run_network(args.binary, pixels, mix, filters, dump)
    if args.output:
        with args.output.open("xb") as fp:
            fp.write(data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, struct.error, subprocess.SubprocessError) as exc:
        sys.exit(f"Devonn network failed: {exc}")
