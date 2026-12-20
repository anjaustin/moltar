#!/usr/bin/env python3
"""Translate one file_test or convolution_test request to one Devonn job."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import devonn
from devonn import BUILD, SOURCE, H, W, decode, digest, run
from fdvt_adapter import VERSION
from filter_reference import reference


def pack_ports(stream):
    """Split one logical layer into alternating 16-byte blocks and zero the tails."""
    port_size = {432: 240, 2304: 1168}[len(stream)]
    return b"".join(
        b"".join(stream[k:k+16] for k in range(start, len(stream), 32)).ljust(port_size, b"\0")
        for start in (0, 16)
    )


def pack_kernel(weights):
    """Independently reproduce the client's two-port coefficient layout."""
    if (len(weights) != 144 or
            any(sum(abs(w) for w in weights[i:i+9]) > 16 for i in range(0, 144, 9))):
        raise ValueError("expected 16 kernels, each with absolute sum <= 16")
    result = bytearray()
    for loop, inputs in ((64, 3), (65, 16), (66, 16)):
        stream = bytearray()
        for i in range(inputs):
            for o in range(16):
                if (loop == 64 and i < 2) or (loop == 65 and o < 2):
                    stream.extend((0, 0, 0, 0, 64, 0, 0, 0, 0))
                elif loop == 66 and i < 2:
                    stream.extend((4 * w) & 255 for w in weights[o*9:o*9+9])
                else:
                    stream.extend(bytes(9))
        result.extend(pack_ports(stream))
    return bytes(result)


def convolution_input(pixels):
    if len(pixels) != 120*90 or any(v > 112 or v % 16 for v in pixels):
        raise ValueError("use 120x90 GRAY8 samples from 0 to 112 in steps of 16")
    source = bytearray([128]) * (2 * W * H)
    for i, sample in enumerate(pixels):
        y, x = divmod(i, 120)
        source[8 * (y * W + x)] += sample
    return bytes(source)


def input_maps(pixels):
    """Predict the two maps preceding the single-plane filter bank."""
    first, second = bytearray(240*180*16), bytearray(120*90*16)
    for i, sample in enumerate(pixels):
        y, x = divmod(i, 120)
        a = (2*y * 240 + 2*x) * 16
        b = i * 16
        first[a:a+16] = bytes([sample // 8]) * 16
        second[b:b+2] = bytes([sample, sample])
    return first, second


def check_input_maps(pixels, planes):
    # Include all channels and spatial positions expected to be zero.
    first, second = input_maps(pixels)
    if first != planes["loop64"] or second != planes["loop65"]:
        raise ValueError("hardware layer input differs from the requested plane")


def crop_output(raw):
    # Valid interior, channel 0 of the actual 120x90x16 output. No arithmetic.
    return b"".join(raw[16*(120*y+41):16*(120*y+55):16] for y in range(31, 45))


def embed(pixels):
    if len(pixels) != 256:
        raise ValueError("expected a 16x16 tile")
    plane = bytearray(120*90)
    for y in range(16):
        start = (y + 30)*120 + 40
        plane[start:start+16] = pixels[16*y:16*y+16]
    return bytes(plane)


def overlaps(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((r[2]-r[0]) * (r[3]-r[1]) for r in (a, b))
    return w*h > 0.35 * (area - w*h)


def suppress(levels, width, height):
    """Host-side greedy NMS over the vendor's signed 10-bit anchor scores."""
    candidates = []
    for level in levels:
        for left, top, right, bottom, score in level:
            box = [max(0, left), max(0, top), min(W, right), min(H, bottom)]
            if score > 0 and box[2] > box[0] and box[3] > box[1]:
                candidates.append((score, box))
    kept = []
    for score, box in sorted(candidates, key=lambda entry: -entry[0]):
        if not any(overlaps(box, prior) for _, prior in kept):
            kept.append((score, box))
    return [{
        "bounds": [box[0]*width//W, box[1]*height//H,
                   (box[2]*width+W-1)//W, (box[3]*height+H-1)//H],
        "score": score / 511,
        "raw_score": score,
    } for score, box in kept]


def prepare(request, pixels):
    width, height = request["width"], request["height"]
    if (type(width) is not int or type(height) is not int or not 0 < width <= 1920
            or not 0 < height <= 1080 or request["version"] != VERSION
            or request["target_build"] != BUILD
            or not re.fullmatch("[0-9a-f]{32}", request["request_id"])
            or request["byte_count"] != len(pixels) or request["input_sha256"] != digest(pixels)
            or type(request["timeout_ms"]) is not int or not 6000 <= request["timeout_ms"] <= 30000):
        raise ValueError("bad request, build, deadline or input digest")
    if request.get("operation") == "convolution_3x3":
        kernel = request["kernel"]
        if ((width, height, request["stride_bytes"], request["pixel_format"]) != (16, 16, 16, "GRAY8")
                or request["divisor"] != 16 or len(kernel) != 3 or any(len(row) != 3 for row in kernel)
                or any(type(v) is not int or not 0 <= v <= 16 for row in kernel for v in row)):
            raise ValueError("unsupported layer configuration")
        weights = bytes(v for row in kernel for v in row)
        if sum(weights) > 16 or digest(weights) != request["kernel_sha256"]:
            raise ValueError("bad kernel sum or digest")
        plane = embed(pixels)
        bank = weights.ljust(144, b"\0")
        return "convolution", plane + bank, convolution_input(plane), pack_kernel(bank)
    if ("operation" in request or request["pixel_format"] != "RGB888"
            or request["stride_bytes"] != width*3 or len(pixels) != width*height*3):
        raise ValueError("unsupported file layout")
    from PIL import Image
    y = Image.frombytes("RGB", (width, height), pixels).convert("L")
    source = bytearray([128]) * (2 * W * H)
    source[::2] = y.resize((W, H), Image.Resampling.LANCZOS).tobytes()
    return "factory", bytes(source), bytes(source), None


def submit(binary, rid, action, payload, yuyv, packed, timeout, dump):
    if dump and not dump.is_dir():
        raise ValueError("DEVONN_DUMP must name an existing private local directory")
    output = run(binary, action, rid.encode("ascii") + payload, timeout)
    job, planes = decode(output, rid, yuyv, packed)
    if dump:
        with (dump / f"{rid}.bin").open("xb") as fp:
            fp.write(output)
    levels = job.pop("levels")
    job["candidate_counts"] = [len(level) for level in levels]
    if action == "convolution":
        check_input_maps(payload[:120*90], planes)
    return job, levels, planes


def completion_text(job):
    return f'waitFrameDone + matching dequeue; aie {job["irq_before"]}->{job["irq_after"]}'


def check_report(result, request, pixels):
    """Check the JSON summary on the caller side, even for a different executable."""
    job = result.get("native")
    devonn.check_native(job)
    if pixels is None:
        raise ValueError("Devonn verification requires the original pixels")
    action, payload, yuyv, packed = prepare(request, pixels)
    devonn.check_input(job, request["request_id"], yuyv, packed)
    counts, hashes = job.get("candidate_counts"), job.get("plane_sha256")
    if (result["job_id"] != f'{job["pid"]}:{job["submitted_ns"]}'
            or result["completion"]["evidence"] != completion_text(job)
            or not isinstance(counts, list) or len(counts) != 3
            or any(type(n) is not int or not 0 <= n <= 1024 for n in counts) or sum(counts) != job["total"]
            or not isinstance(hashes, dict) or hashes.keys() != devonn.SLICES.keys()
            or not all(map(devonn.is_digest, hashes.values()))):
        raise ValueError("inconsistent Devonn completion report")
    expected = dict(devonn.pyramid(yuyv))
    if action == "convolution":
        expected["loop64"], expected["loop65"] = input_maps(payload[:-144])
        expected["loop66"] = reference(payload[:-144], payload[-144:])
        layer = result.get("layer_output")
        if (result.get("layer_configuration") != job["configuration"] or not isinstance(layer, dict)
                or layer.get("evidence") != "loop66 SHA-256 " + hashes["loop66"]
                or job["readback_sha256"] != digest(b"".join(expected.values()))):
            raise ValueError("inconsistent Devonn layer evidence")
    elif not isinstance(result.get("faces"), list) or len(result["faces"]) > job["total"]:
        raise ValueError("face count inconsistent with native candidates")
    if any(hashes[name] != digest(data) for name, data in expected.items()):
        raise ValueError("reported plane digest differs from the requested computation")


def execute(binary, request, pixels, dump=None):
    action, payload, yuyv, packed = prepare(request, pixels)
    job, levels, planes = submit(binary, request["request_id"], action, payload, yuyv,
                                packed, request["timeout_ms"] / 1000, dump)
    # There is no kernel-issued sequence number. This identifies the one
    # submission in this process, linked by the native dequeued buffers.
    jid = f'{job["pid"]}:{job["submitted_ns"]}'
    result = {key: request[key] for key in ("version", "request_id", "input_sha256", "target_build")}
    result.update(
        status="ok", backend="fdvt", job_id=jid, result_job_id=jid, native=job,
        completion={"status": "ok", "source": SOURCE, "job_id": jid, "evidence": completion_text(job)},
    )
    if action == "convolution":
        if planes["loop66"] != reference(payload[:-144], payload[-144:]):
            raise ValueError("loop66 differs from full tile reference")
        result.update(
            operation=request["operation"], kernel_sha256=digest(payload[-144:-135]),
            layer_configuration=job["configuration"],
            layer_output={"source": "fdvt_layer", "width": 14, "height": 14,
                          "gray8_hex": crop_output(planes["loop66"]).hex(),
                          "evidence": "loop66 SHA-256 " + job["plane_sha256"]["loop66"]},
        )
    else:
        result["faces"] = suppress(levels, request["width"], request["height"])
    return result


def main():
    binary = Path(os.environ["DEVONN_CLIENT"])
    dump = Path(os.environ["DEVONN_DUMP"]) if "DEVONN_DUMP" in os.environ else None
    stream = sys.stdin.buffer
    request = json.loads(stream.readline(4096))
    size = request["byte_count"]
    if type(size) is not int or not 0 < size <= 1920*1080*3:
        raise ValueError("invalid input length")
    print(json.dumps(execute(binary, request, stream.read(size+1), dump)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"Devonn FDVT adapter failed: {exc}")
