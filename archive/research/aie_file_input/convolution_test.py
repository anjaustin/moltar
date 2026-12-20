"""Check whether different coefficients change one FDVT convolution's numeric output."""

import argparse
import hashlib
import json
import subprocess
import uuid
from pathlib import Path

from fdvt_adapter import VERSION, check_completion, run_adapter

SIZE = 16
OUTPUT_SIZE = SIZE - 2
DIVISOR = 16
IMPULSE = 96
KERNELS = {
    "identity": ((0, 0, 0), (0, 16, 0), (0, 0, 0)),
    "blur": ((1, 2, 1), (2, 4, 2), (1, 2, 1)),
    "asymmetric": ((0, 1, 2), (0, 4, 8), (0, 0, 1)),
}
IMPULSE_WINDOWS = {
    "identity": ((0, 0, 0), (0, 96, 0), (0, 0, 0)),
    "blur": ((6, 12, 6), (12, 24, 12), (6, 12, 6)),
    "asymmetric": ((6, 0, 0), (48, 24, 0), (12, 6, 0)),
}


def reference(pixels, weights):
    output = bytearray()
    for y in range(OUTPUT_SIZE):
        for x in range(OUTPUT_SIZE):
            total = sum(
                pixels[(y + dy) * SIZE + x + dx] * coefficient
                for dy, row in enumerate(weights)
                for dx, coefficient in enumerate(row)
            )
            value, remainder = divmod(total, DIVISOR)
            if remainder:
                raise ValueError("test input must produce exact division")
            output.append(value)
    return bytes(output)


def prepare_cases():
    center = SIZE // 2
    impulse = bytearray(SIZE * SIZE)
    impulse[center * SIZE + center] = IMPULSE
    pattern = bytes(
        DIVISOR * ((3 * x + 5 * y + x * y) % 8)
        for y in range(SIZE)
        for x in range(SIZE)
    )
    cases = []
    for name, pixels in (("impulse", bytes(impulse)), ("pattern", pattern)):
        outputs = set()
        for kernel, weights in KERNELS.items():
            expected = reference(pixels, weights)
            if name == "impulse":
                start = center - 2  # The valid output drops one pixel on each edge.
                window = tuple(
                    tuple(expected[y * OUTPUT_SIZE + start:y * OUTPUT_SIZE + start + 3])
                    for y in range(start, start + 3)
                )
                if window != IMPULSE_WINDOWS[kernel]:
                    raise ValueError(f"reference impulse disagrees with the known {kernel} output")
            outputs.add(expected)
            cases.append((f"{name}/{kernel}", pixels, weights, expected))
        if len(outputs) != len(KERNELS):
            raise ValueError(f"{name} fails to distinguish the kernels")
    _, pixels, weights, expected = cases[0]
    cases.append(("impulse/identity-repeat", pixels, weights, expected))
    return cases


def make_request(pixels, weights):
    kernel_bytes = bytes(value for row in weights for value in row)
    return {
        "version": VERSION,
        "operation": "convolution_3x3",
        "request_id": uuid.uuid4().hex,
        "width": SIZE,
        "height": SIZE,
        "stride_bytes": SIZE,
        "pixel_format": "GRAY8",
        "byte_count": len(pixels),
        "input_sha256": hashlib.sha256(pixels).hexdigest(),
        "kernel": weights,
        "kernel_sha256": hashlib.sha256(kernel_bytes).hexdigest(),
        "divisor": DIVISOR,
    }


def check_output(result, request, expected):
    if result.get("operation") != request["operation"]:
        raise ValueError("adapter did not return a convolution result")
    if result.get("kernel_sha256") != request["kernel_sha256"]:
        raise ValueError("device coefficients do not match the requested kernel")
    layer = result.get("layer_configuration")
    if not isinstance(layer, str) or not layer.strip():
        raise ValueError("missing device layer configuration")
    output = result.get("layer_output")
    if (
        not isinstance(output, dict)
        or output.get("source") != "fdvt_layer"
        or output.get("width") != OUTPUT_SIZE
        or output.get("height") != OUTPUT_SIZE
        or not isinstance(output.get("evidence"), str)
        or not output["evidence"].strip()
    ):
        raise ValueError("missing raw layer readback or unexpected output dimensions")
    encoded = output.get("gray8_hex")
    if not isinstance(encoded, str) or len(encoded) != 2 * len(expected):
        raise ValueError("raw layer output has the wrong byte count")
    actual = bytes.fromhex(encoded)
    if len(actual) != len(expected):
        raise ValueError("raw layer output has the wrong byte count")
    if actual != expected:
        index = next(i for i, (got, want) in enumerate(zip(actual, expected)) if got != want)
        y, x = divmod(index, OUTPUT_SIZE)
        raise ValueError(f"pixel ({x},{y}): expected {expected[index]}, got {actual[index]}")
    return layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="trusted adapter for an authorized FDVT layer test")
    parser.add_argument("--target-build", help="exact target fingerprint, required with --adapter")
    parser.add_argument("--completion-source", help="documented FDVT completion source for --adapter")
    parser.add_argument("--timeout", type=int, default=8, help="adapter deadline per job, in seconds (1–30)")
    args = parser.parse_args()
    if args.adapter and not (args.target_build and args.completion_source):
        parser.error("--adapter requires --target-build and --completion-source")
    if not 1 <= args.timeout <= 30:
        parser.error("--timeout must be between 1 and 30 seconds")

    label = "preparation"
    try:
        adapter = args.adapter.resolve(strict=True) if args.adapter else None
        jobs = set()
        layer = None
        records = []
        for label, pixels, weights, expected in prepare_cases():
            request = make_request(pixels, weights)
            record = {"case": label, "request": request}
            if adapter:
                request.update(target_build=args.target_build, timeout_ms=args.timeout * 1000)
                result = run_adapter(adapter, request, pixels)
                job_id = check_completion(result, request, args.completion_source, pixels=pixels)
                if job_id in jobs:
                    raise ValueError("adapter reused a previous device job identifier")
                detected_layer = check_output(result, request, expected)
                if layer is not None and detected_layer != layer:
                    raise ValueError("native layer configuration changed between jobs")
                layer = detected_layer
                jobs.add(job_id)
                record["adapter_result"] = result
            else:
                record["input_gray8_hex"] = pixels.hex()
                record["expected_gray8_hex"] = expected.hex()
            records.append(record)
        print(json.dumps({
            "status": "adapter_results_checked" if adapter else "reference_only",
            "output_width": OUTPUT_SIZE,
            "output_height": OUTPUT_SIZE,
            "cases": records,
        }, indent=2))
    except subprocess.TimeoutExpired:
        parser.exit(1, f"FDVT {label} timed out; device job and buffer release are unconfirmed.\n")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"FDVT {label}: {error}\n")


if __name__ == "__main__":
    main()
