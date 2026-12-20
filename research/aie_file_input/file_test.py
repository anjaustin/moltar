"""Prepare a saved image and check one result from a matched FDVT adapter."""

import argparse
import hashlib
import json
import subprocess
import uuid
from pathlib import Path

from fdvt_adapter import VERSION, check_completion, run_adapter
from PIL import Image, ImageOps

GRAY = (128, 128, 128)
MAX_SOURCE_PIXELS = 24_000_000


def size_arg(value):
    try:
        width, height = map(int, value.split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT") from error
    if not (1 <= width <= 1920 and 1 <= height <= 1080):
        raise argparse.ArgumentTypeError("use dimensions within 1920x1080")
    return width, height


def point_arg(value):
    try:
        x, y = map(int, value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use X,Y") from error
    return x, y


def prepare_pixels(path, size):
    canvas = Image.new("RGB", size, GRAY)
    if path is not None:
        with Image.open(path, formats=("PNG", "JPEG")) as source:
            if source.width * source.height > MAX_SOURCE_PIXELS or getattr(source, "n_frames", 1) != 1:
                raise ValueError("use a single PNG or JPEG of at most 24 megapixels")
            picture = ImageOps.exif_transpose(source).convert("RGBA")
        picture.thumbnail(size, Image.Resampling.LANCZOS)
        origin = ((canvas.width - picture.width) // 2, (canvas.height - picture.height) // 2)
        canvas.paste(picture, origin, picture.getchannel("A"))
    return canvas.tobytes()


def checked_result(result, request, completion_source, expected_count, points, *, pixels=None):
    check_completion(result, request, completion_source, pixels=pixels)

    faces = result.get("faces")
    if not isinstance(faces, list):
        raise TypeError("response has no face result list")
    if expected_count is not None and len(faces) != expected_count:
        raise ValueError(f"expected {expected_count} faces, got {len(faces)}")

    for face in faces:
        if not isinstance(face, dict):
            raise TypeError("invalid face entry")
        bounds, score = face.get("bounds"), face.get("score")
        if not isinstance(bounds, list) or len(bounds) != 4 or any(type(n) is not int for n in bounds):
            raise ValueError("face bounds must be four integer coordinates")
        left, top, right, bottom = bounds
        if not (0 <= left < right <= request["width"] and 0 <= top < bottom <= request["height"]):
            raise ValueError("face bounds are outside the submitted image")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("face score is outside the normalized [0, 1] range")

    matched_faces = set()
    for x, y in points:
        matches = [
            index for index, face in enumerate(faces)
            if face["bounds"][0] <= x < face["bounds"][2]
            and face["bounds"][1] <= y < face["bounds"][3]
        ]
        if len(matches) != 1 or matches[0] in matched_faces:
            raise ValueError(f"expected a distinct face at ({x}, {y})")
        matched_faces.add(matches[0])
    return len(faces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="saved PNG or JPEG")
    source.add_argument("--blank", action="store_true", help="uniform gray negative control")
    parser.add_argument("--size", type=size_arg, default=(640, 480), help="host RGB dimensions")
    parser.add_argument(
        "--adapter", type=Path, help="trusted executable using the matched vendor interface",
    )
    parser.add_argument("--target-build", help="exact target fingerprint, required with --adapter")
    parser.add_argument(
        "--completion-source", help="documented hardware completion source, required with --adapter",
    )
    parser.add_argument("--timeout", type=int, default=8, help="adapter deadline in seconds (1–30)")
    parser.add_argument("--expect-faces", type=int, help="expected result count (zero for --blank)")
    parser.add_argument(
        "--expect-at", type=point_arg, action="append", default=[],
        help="expected face point in host pixels",
    )
    args = parser.parse_args()

    if args.adapter and not (args.target_build and args.completion_source):
        parser.error("--adapter requires --target-build and --completion-source")
    if not 1 <= args.timeout <= 30:
        parser.error("--timeout must be between 1 and 30 seconds")
    width, height = args.size
    if any(not (0 <= x < width and 0 <= y < height) for x, y in args.expect_at):
        parser.error("--expect-at points must be inside the prepared image")
    expected_count = args.expect_faces
    if args.blank:
        if args.expect_at or expected_count not in (None, 0):
            parser.error("the blank control expects zero faces")
        expected_count = 0
    if expected_count is None and args.expect_at:
        expected_count = len(args.expect_at)
    if expected_count is not None and expected_count < len(args.expect_at):
        parser.error("--expect-faces must cover all --expect-at points")

    try:
        pixels = prepare_pixels(args.image, args.size)
        request = {
            "version": VERSION,
            "request_id": uuid.uuid4().hex,
            "pixel_format": "RGB888",
            "width": width,
            "height": height,
            "stride_bytes": width * 3,
            "byte_count": len(pixels),
            "input_sha256": hashlib.sha256(pixels).hexdigest(),
        }
        if not args.adapter:
            print(json.dumps({"status": "prepared_only", **request}, indent=2))
            return

        adapter = args.adapter.resolve(strict=True)
        request.update(target_build=args.target_build, timeout_ms=args.timeout * 1000)
        result = run_adapter(adapter, request, pixels)
        face_count = checked_result(result, request, args.completion_source, expected_count, args.expect_at,
                                    pixels=pixels)
        print(json.dumps({
            "status": "adapter_result_checked",
            "face_count": face_count,
            "request": request,
            "adapter_result": result,
        }, indent=2))
    except subprocess.TimeoutExpired:
        parser.exit(1, "FDVT adapter timed out; device job and buffer release are unconfirmed.\n")
    except (TypeError, ValueError, OSError, Image.DecompressionBombError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"FDVT file test: {error}\n")


if __name__ == "__main__":
    main()
