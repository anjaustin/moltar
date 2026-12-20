"""Check 16 simultaneous signed 3x3 filters on the full Devonn loop-66 plane."""

import argparse
import json
import os
import struct
import subprocess
import sys
import uuid
from pathlib import Path

from convolution_test import KERNELS
from devonn import BUILD, digest
from devonn_adapter import convolution_input, pack_kernel, submit
from filter_reference import CHANNELS, HEIGHT, WIDTH, reference


def pattern():
    return bytes(16 * ((3*x + 5*y + x*y + x//7 + y//13) % 8)
                 for y in range(HEIGHT) for x in range(WIDTH))


def default_weights():
    # Each of the first nine output channels copies one position in the window.
    taps = tuple(16 * (i == j) for i in range(9) for j in range(9))
    dx = (-2, 0, 2, -4, 0, 4, -2, 0, 2)
    dy = (-2, -4, -2, 0, 0, 0, 2, 4, 2)
    edges = dx + tuple(-v for v in dx) + dy + tuple(-v for v in dy)
    laplacian = (0, -2, 0, -2, 8, -2, 0, -2, 0)
    return taps + sum(KERNELS["blur"], ()) + sum(KERNELS["asymmetric"], ()) + edges + laplacian


def run_bank(binary, pixels, weights, dump=None):
    yuyv = convolution_input(pixels)
    packed = pack_kernel(weights)
    logical = struct.pack("144b", *weights)
    job, _, planes = submit(binary, uuid.uuid4().hex, "convolution", pixels + logical,
                            yuyv, packed, 12, dump)
    actual = planes["loop66"]
    expected = reference(pixels, weights)
    if actual != expected:
        i = next(i for i, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1])
        y, x = divmod(i // CHANNELS, WIDTH)
        raise ValueError(f"({x},{y}), channel {i%CHANNELS}: expected {expected[i]}, got {actual[i]}")
    report = {
        "status": "full_plane_checked", "target_build": BUILD, "native": job,
        "input_sha256": digest(pixels), "weights_sha256": digest(logical),
        "shape_hwc": [HEIGHT, WIDTH, CHANNELS], "exact_bytes": len(actual),
    }
    return report, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=os.environ.get("DEVONN_CLIENT"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="120x90 bytes, values 0,16,...,112")
    inputs.add_argument("--image", type=Path, help="PNG/JPEG to convert to eight gray levels")
    parser.add_argument("--weights", type=Path, help="16 row-major kernels, 144 signed bytes")
    parser.add_argument("--output", type=Path, help="save verified native HWC bytes")
    args = parser.parse_args()
    if not args.binary:
        parser.error("set DEVONN_CLIENT or provide --binary")
    if args.output and args.output.exists():
        parser.error("--output must be a new file")
    pixels = pattern()
    if args.input:
        pixels = args.input.read_bytes()
    if args.image:
        from file_test import prepare_pixels
        from PIL import Image

        rgb = prepare_pixels(args.image, (WIDTH, HEIGHT))
        gray = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb).convert("L")
        pixels = bytes((v // 32) * 16 for v in gray.tobytes())
    weights = default_weights() if not args.weights else struct.unpack("144b", args.weights.read_bytes())
    dump = Path(os.environ["DEVONN_DUMP"]) if "DEVONN_DUMP" in os.environ else None
    report, actual = run_bank(args.binary, pixels, weights, dump)
    if args.output:
        with args.output.open("xb") as fp:
            fp.write(actual)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, struct.error, subprocess.SubprocessError) as exc:
        sys.exit(f"Devonn filter bank failed: {exc}")
