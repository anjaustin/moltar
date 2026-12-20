"""Offline replay of the Moto's captures. No ADB, hardware, or network access."""

import copy
import gzip
import importlib.util
import json
import os
import struct
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import audit
import bank_test as bank
import convolution_test as conv
import devonn
import devonn_adapter as adapter
import network_test as net
import readback
from fdvt_adapter import check_completion, run_adapter

EVIDENCE = Path(__file__).with_name("evidence")
JOBS = {item["case"]: item for item in
        map(json.loads, devonn.evidence("jobs.jsonl", devonn.LEDGER).splitlines())}


def capture(name):
    raw = gzip.decompress((EVIDENCE / f"{name}.bin.gz").read_bytes())
    if devonn.digest(raw) != JOBS[name]["capture_sha256"]:
        raise ValueError("saved capture checksum mismatch")
    return raw


def request_for(name, pixels, weights):
    request = conv.make_request(pixels, weights)
    request.update(request_id=JOBS[name]["native"]["request_id"],
                   target_build=devonn.BUILD, timeout_ms=12000)
    return request


def networks():
    mix, filters = net.default_weights()
    other_mix = struct.unpack("16b", (EVIDENCE / "alternative.mix").read_bytes())
    other_filters = struct.unpack("1152b", (EVIDENCE / "alternative.filters").read_bytes())
    return (
        ("network", mix, filters),
        ("network-filters", mix, other_filters),
        ("network-both", other_mix, other_filters),
        ("network-repeat", mix, filters),
    )


class Replay(unittest.TestCase):
    def test_one_interrupt_and_one_dequeue_per_job(self):
        jobs = [r["native"] for r in JOBS.values()]
        self.assertEqual(len(jobs), 16)
        self.assertEqual(len({j["request_id"] for j in jobs}), len(jobs))
        self.assertEqual(len({(j["pid"], j["submitted_ns"]) for j in jobs}), len(jobs))
        for i, j in enumerate(jobs):
            devonn.check_native(j)
            self.assertEqual(j["target_build"], devonn.BUILD)
            self.assertEqual(j["configuration"], devonn.CONFIG)
            self.assertEqual((j["wait"], j["dequeued"], j["buffers_matched"], j["released"]),
                             (1, 1, True, True))
            self.assertEqual(j["irq_after"], j["irq_before"] + 1)
            self.assertLess(j["submitted_ns"], j["done_ns"])
            self.assertEqual(sum(j["candidate_counts"]), j["total"])
            if i:
                self.assertEqual(jobs[i-1]["irq_after"], j["irq_before"])
                self.assertLess(jobs[i-1]["done_ns"], j["submitted_ns"])

    def test_seven_crops_and_complete_feature_maps(self):
        inputs = {}
        kernels = {}
        outputs = {}
        for label, pixels, weights, expected in conv.prepare_cases():
            name = label.replace("/", "-")
            record = JOBS[name]
            raw = capture(name)
            request = request_for(name, pixels, weights)
            with self.subTest(case=label), patch.object(adapter, "run", return_value=raw) as transport:
                result = adapter.execute(None, request, pixels)
                check_completion(result, request, devonn.SOURCE, pixels=pixels)
                conv.check_output(result, request, expected)
                job = result["native"]
                self.assertEqual(job, record["native"])
                payload = transport.call_args.args[2][32:]
                self.assertEqual(devonn.digest(payload[:-144]), record["input_sha256"])
                self.assertEqual(devonn.digest(payload[-144:]), record["weights_sha256"])
                # This also covers the halo outside the tile and all unused channels.
                entire = bank.reference(payload[:-144], payload[-144:])
                self.assertEqual(devonn.digest(entire), job["plane_sha256"]["loop66"])
                inputs.setdefault(pixels, set()).add(
                    (job["yuyv_sha256"], job["plane_sha256"]["loop65"]))
                kernels.setdefault(weights, set()).add(job["native_kernel_sha256"])
                outputs.setdefault(pixels, set()).add(job["readback_sha256"])
        self.assertEqual([len(v) for v in inputs.values()], [1, 1])
        self.assertEqual([len(v) for v in kernels.values()], [1, 1, 1])
        self.assertEqual(len(set.union(*kernels.values())), 3)
        self.assertEqual([len(v) for v in outputs.values()], [3, 3])
        self.assertEqual(JOBS["impulse-identity"]["native"]["readback_sha256"],
                         JOBS["impulse-identity-repeat"]["native"]["readback_sha256"])

    def test_signed_filter_banks(self):
        outputs = []
        for name, weights in (
            ("bank", bank.default_weights()),
            ("bank-custom", struct.unpack("144b", (EVIDENCE / "heldout.weights").read_bytes())),
        ):
            record = JOBS[name]
            rid = record["native"]["request_id"]
            with patch.object(adapter, "run", return_value=capture(name)), \
                    patch.object(bank.uuid, "uuid4") as request:
                request.return_value.hex = rid
                report, data = bank.run_bank(None, bank.pattern(), weights)
                self.assertEqual(report["native"], record["native"])
                self.assertEqual(report["weights_sha256"], record["weights_sha256"])
                self.assertEqual(report["input_sha256"], record["input_sha256"])
                self.assertEqual(len(data), 172800)
                outputs.append(data)
        self.assertEqual(sum(a != b for a, b in zip(*outputs)), 165434)
        self.assertEqual(outputs[0][4::16], bank.pattern())  # Center-tap identity

    def test_two_programmable_stages(self):
        pixels = net.pattern()
        maps = []
        for name, mix, filters in networks():
            record = JOBS[name]
            raw = capture(name)
            rid = record["native"]["request_id"]
            with self.subTest(case=name), patch.object(adapter, "run", return_value=raw), \
                    patch.object(net.uuid, "uuid4") as request:
                request.return_value.hex = rid
                report, actual = net.run_network(None, pixels, mix, filters)
                for field in ("native", "input_sha256", "weights_sha256", "mix_sha256", "filters_sha256"):
                    self.assertEqual(report[field], record[field])
                data = raw.split(b"\n", 1)[1]
                self.assertEqual(actual, data[-172800:])
                maps.append(data)
        # Hold the input and the entire first stage fixed, then hold the
        # second-stage weights fixed. Count differences in the captured bytes.
        first, changed_filters, changed_both, repeat = maps
        self.assertEqual(first, repeat)
        self.assertTrue(first[:-172800] == changed_filters[:-172800])
        self.assertTrue(changed_filters[:-345600] == changed_both[:-345600])
        self.assertEqual(sum(x != y for x, y in zip(first[-172800:], changed_filters[-172800:])), 170187)
        self.assertEqual(sum(x != y for x, y in zip(changed_filters[-345600:-172800],
                                                   changed_both[-345600:-172800])), 125096)
        self.assertEqual(sum(x != y for x, y in zip(changed_filters[-172800:], changed_both[-172800:])), 169290)

        # Check specific functions without using either convolution reference.
        out = first[-172800:]
        a, b = pixels[:net.N], pixels[net.N:]
        self.assertEqual(set(a), set(range(128)))
        self.assertEqual(set(b), set(range(128)))
        self.assertEqual(out[0::16], a)
        self.assertEqual(out[1::16], b)
        self.assertEqual(out[4::16], bytes((x+y+1)//2 for x, y in zip(a, b)))
        self.assertEqual(out[5::16], bytes(min(127, x+y) for x, y in zip(a, b)))
        self.assertEqual(out[6::16], bytes((x+8)//16 for x in a))
        self.assertEqual(out[8::16], bytes(abs(x-y) for x, y in zip(a, b)))

    @unittest.skipUnless(os.getenv("AIE_FDVT_LIB"), "optional matched vendor ELF")
    def test_vendor_tables_and_full_kernel_digests(self):
        from verify_tables import emulate

        factory = emulate(Path(os.environ["AIE_FDVT_LIB"]))
        patches = {}
        for label, pixels, weights, _ in conv.prepare_cases():
            name = label.replace("/", "-")
            patches[name] = adapter.prepare(request_for(name, pixels, weights), pixels)[3]
        patches["bank"] = patches["bank-image"] = adapter.pack_kernel(bank.default_weights())
        patches["bank-custom"] = adapter.pack_kernel(struct.unpack("144b", (EVIDENCE / "heldout.weights").read_bytes()))
        for name, mix, filters in networks():
            patches[name] = net.encode(net.pattern(), mix, filters)[2]
        for name, record in JOBS.items():
            kernel = factory
            if name in patches:
                self.assertEqual(len(patches[name]), 5152)
                self.assertEqual(devonn.digest(patches[name]), record["native"]["packed_sha256"])
                kernel = factory[:326400] + patches[name] + factory[331552:]
            self.assertEqual(devonn.digest(kernel), record["native"]["native_kernel_sha256"])

    def test_chart_boxes_and_blank_control(self):
        chart = JOBS["chart"]
        boxes = adapter.suppress(chart["anchors"], 640, 480)
        self.assertEqual(boxes, chart["faces"])
        self.assertEqual(len(boxes), 3)
        self.assertEqual([len(level) for level in chart["anchors"]], [0, 125, 48])
        self.assertEqual(chart["native"]["native_kernel_sha256"], devonn.FACTORY)
        for x, box in zip((110, 320, 555), sorted(boxes, key=lambda f: f["bounds"][0])):
            left, top, right, bottom = box["bounds"]
            self.assertTrue(left <= x < right and top <= 230 < bottom)
        gray = bytes([128]) * (480*360*2)
        blank, planes = devonn.decode(capture("blank"), JOBS["blank"]["native"]["request_id"], gray)
        self.assertEqual(blank["levels"], [[], [], []])
        for level in range(3):
            self.assertEqual(set(planes[f"pyramid{level}"]), {128})

    def test_readback_layout(self):
        job, maps = readback.load(EVIDENCE / "network.bin.gz")
        self.assertEqual(job["plane_sha256"], JOBS["network"]["native"]["plane_sha256"])
        a = net.pattern()[:net.N]
        self.assertEqual(readback.channel(maps, "loop66", 0), a)
        for c in range(3):
            self.assertEqual(readback.channel(maps, "pyramid2", c), bytes(128 + (v & 124) for v in a))
        for i in (-1, 16):
            with self.assertRaises(ValueError):
                readback.channel(maps, "loop64", i)

    @unittest.skipUnless(os.getenv("AIE_ITS_CHART"), "optional original ITS chart")
    def test_external_chart(self):
        from file_test import checked_result, prepare_pixels
        from PIL import Image

        path = Path(os.environ["AIE_ITS_CHART"])
        self.assertEqual(devonn.digest(path.read_bytes()), JOBS["chart"]["fixture_sha256"])
        rgb = prepare_pixels(path, (640, 480))
        self.assertEqual(devonn.digest(rgb), JOBS["chart"]["input_sha256"])
        blank = JOBS["blank"]["native"]
        gray = prepare_pixels(None, (640, 480))
        req = {"version": 1, "request_id": blank["request_id"], "pixel_format": "RGB888",
               "width": 640, "height": 480, "byte_count": len(gray), "input_sha256": devonn.digest(gray),
               "stride_bytes": 1920, "target_build": devonn.BUILD, "timeout_ms": 12000}
        with patch.object(adapter, "run", return_value=capture("blank")):
            result = adapter.execute(None, req, gray)
            self.assertEqual(result["native"], blank)
            self.assertEqual(checked_result(result, req, devonn.SOURCE, 0, [], pixels=gray), 0)
        luma = Image.frombytes("RGB", (640, 480), rgb).convert("L").resize(
            (480, 360), Image.Resampling.LANCZOS)
        yuyv = bytearray([128]) * (480*360*2)
        yuyv[::2] = luma.tobytes()
        self.assertEqual(devonn.digest(yuyv), JOBS["chart"]["native"]["yuyv_sha256"])
        for i in range(3):
            samples = bytes(luma.getpixel((x, y))
                            for y in range(0, 360, 1 << i) for x in range(0, 480, 1 << i))
            self.assertEqual(devonn.digest(samples * 3),
                             JOBS["chart"]["native"]["plane_sha256"][f"pyramid{i}"])
        rgb = prepare_pixels(path, (120, 90))
        pixels = bytes((v // 32) * 16 for v in Image.frombytes("RGB", (120, 90), rgb).convert("L").tobytes())
        saved = JOBS["bank-image"]
        self.assertEqual(devonn.digest(pixels), saved["input_sha256"])
        # This capture was omitted to avoid distributing a derived chart.
        # Regenerate every expected byte and compare the original payload digest.
        frame = adapter.convolution_input(pixels)
        self.assertEqual(devonn.digest(frame), saved["native"]["yuyv_sha256"])
        pyramid = [
            b"".join(frame[y*960:(y+1)*960:2*step] for y in range(0, 360, step)) * 3
            for step in (1, 2, 4)
        ]
        tensors = pyramid + list(adapter.input_maps(pixels)) + [bank.reference(pixels, bank.default_weights())]
        self.assertEqual({key: devonn.digest(value) for key, value in zip(devonn.LAYOUT, tensors)},
                         saved["native"]["plane_sha256"])
        self.assertEqual(devonn.digest(b"".join(tensors)), saved["native"]["readback_sha256"])


class Challenge(unittest.TestCase):
    def test_kernel_trace_and_frozen_predictions(self):
        _, results, timings = audit.replay()
        self.assertEqual(sum(map(len, results.values())), 12_020_400)
        self.assertEqual(sorted(row["off_cpu_us"] for row in timings.values())[3], 11826)
        base = results["base"]
        self.assertEqual(base, results["repeat"])
        self.assertEqual(base[:-172800], results["one-tap"][:-172800])
        changes = [i for i, (a, b) in enumerate(zip(base[-172800:], results["one-tap"][-172800:])) if a != b]
        self.assertEqual(len(changes), 9314)
        self.assertEqual({i % 16 for i in changes}, {12})
        self.assertEqual(results["zero-mix"][-345600:], bytes(345600))
        self.assertEqual(results["permute"][-172800:], base[-172800:])
        self.assertEqual(sum(a != b for a, b in zip(base, results["permute"])), 170474)
        ab = set()
        for name in ("base", "other-pairs"):
            out = results[name][-172800:]
            ab.update(zip(out[::16], out[1::16]))
        self.assertEqual(ab, {(a, b) for a in range(128) for b in range(128)})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional independent matrix reference")
    def test_independent_arithmetic_and_alternatives(self):
        plan, results, _ = audit.replay()
        lib = os.getenv("AIE_FDVT_LIB")
        report = audit.arithmetic(plan, results, Path(lib) if lib else None)
        self.assertEqual(report["relations"], {
            "tap_changed_bytes": 9314, "bit_changed_bytes": 58, "bit_changed_pixels": 9,
            "permuted_hidden_bytes": 170474, "ordered_pairs": 16384,
        })
        errors = report["base_alternative_model_errors"]
        self.assertEqual(errors["skip_hidden_rounding_and_clamp"], 55828)
        self.assertEqual(errors["output_ties_to_even"], 2074)
        self.assertEqual(report["mock_completion_controls"], 7 if lib else 0)

    def test_reject_trace_contradictions_without_relying_on_checksums(self):
        before, base, *rest = audit.traces()
        meta, events = base
        marker = events[0][2]
        pos = next(i for i, row in enumerate(events) if row[3] == audit.IRQ[0])
        # A minimal window suffices: check_trace needs only association and timing.
        job = {"pid": int(marker), "irq_before": 591, "irq_after": 592,
               "submitted_ns": events[pos-2][0]*1000, "done_ns": events[pos+11][0]*1000}
        self.assertEqual(audit.check_trace(meta, events, job)["off_cpu_us"], 12020)
        for field, value in (("pid", 1), ("irq_after", 593), ("done_ns", events[pos][0]*1000)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check_trace(meta, events, {**job, field: value})
        for offset, desc in ((-2, "sys_enter 29 4 c0104e0c"), (-1, "out R"), (0, "irq_handler_entry irq=120 name=isp"),
                             (1, "irq_handler_exit irq=120 ret=unhandled"), (3, "sys_exit 29 -1")):
            changed = events.copy()
            changed[pos+offset] = (*events[pos+offset][:3], desc)
            with self.subTest(event=desc), self.assertRaises(ValueError):
                audit.check_trace(meta, changed, job)
        with self.assertRaises(ValueError):
            audit.check_trace(meta, events[:-1], job)
        with self.assertRaises(ValueError):
            audit.check_trace(*rest[0], job)
        with self.assertRaises(ValueError):
            audit.check_trace({**before[0], "outer_irq": [591, 592]}, before[1], None)


class Rejection(unittest.TestCase):
    def setUp(self):
        _, self.pixels, weights, self.expected = conv.prepare_cases()[5]
        self.req = request_for("pattern-asymmetric", self.pixels, weights)
        self.raw = capture("pattern-asymmetric")
        self.header, self.data = self.raw.split(b"\n", 1)

    def replay(self, raw):
        with patch.object(adapter, "run", return_value=raw):
            return adapter.execute(None, self.req, self.pixels)

    def test_bad_native_evidence(self):
        original = json.loads(self.header)
        for key, value in (
            ("request_id", "stale"), ("target_build", "wrong"), ("wait", 0), ("dequeued", 0),
            ("irq_after", original["irq_before"]), ("irq_after", original["irq_before"] + 2),
            ("released", False), ("buffers_matched", False), ("configuration", "other"),
            ("yuyv_sha256", "other"), ("packed_sha256", "other"), ("native_kernel_sha256", devonn.FACTORY),
            ("native_kernel_sha256", "0"*64), ("native_kernel_sha256", "a"*64), ("wait", True),
            ("readback_sha256", "other"), ("done_ns", original["submitted_ns"]),
            ("done_ns", original["submitted_ns"]+1),
            ("levels", [[], []]), ("levels", [[[1, 2]], [], []]), ("total", 2),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.replay(json.dumps({**original, key: value}).encode() + b"\n" + self.data)
        with self.assertRaises(ValueError):
            self.replay(self.raw[:-1])
        with self.assertRaises(ValueError):
            self.replay(capture("pattern-blur"))

    def test_rehashed_but_incorrect_numeric_readback(self):
        crop = -172800 + 16*(120*31 + 41)
        for index in (0, 680400, -345600, crop, crop+1, -16, -1):
            data = bytearray(self.data)
            data[index] ^= 1
            header = json.loads(self.header)
            header["readback_sha256"] = devonn.digest(data)
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.replay(json.dumps(header).encode() + b"\n" + data)

    def test_reject_relabelled_capture_at_launch(self):
        header = json.loads(self.header)
        before, after = header["irq_before"], header["irq_after"]
        raw = json.dumps({**header, "request_id": "7"*32}).encode() + b"\n" + self.data
        # A request ID alone cannot distinguish this from a new run.
        with self.assertRaisesRegex(ValueError, "counter"):
            devonn.check_launch("convolution", raw, after, after + 1, 100_000_000)
        with self.assertRaisesRegex(ValueError, "interval"):
            devonn.check_launch("convolution", raw, before, after, 1000)
        with self.assertRaisesRegex(ValueError, "setup"):
            devonn.check_launch("setup", b"", before, after, 100_000_000)
        devonn.check_launch("convolution", self.raw, before, after, 100_000_000)

    def test_reject_cpu_only_envelope_and_conflicting_native_summary(self):
        original = self.replay(self.raw)
        envelope = {k: v for k, v in original.items() if k != "native"}
        # Correct crop, identifiers and a plausible description are insufficient.
        conv.check_output(envelope, self.req, self.expected)
        with self.assertRaises(ValueError):
            check_completion(envelope, self.req, devonn.SOURCE, pixels=self.pixels)
        for key, value in (("request_id", "7"*32), ("pid", 1), ("irq_before", 1),
                           ("readback_sha256", "f"*64), ("candidate_counts", [1, 0, 0]),
                           ("plane_sha256", dict(original["native"]["plane_sha256"], loop65="e"*64))):
            modified = copy.deepcopy(original)
            modified["native"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                check_completion(modified, self.req, devonn.SOURCE, pixels=self.pixels)

    def test_reject_consistent_adapter_replay_without_new_interrupt(self):
        report = self.replay(self.raw)
        check_completion(report, self.req, devonn.SOURCE, pixels=self.pixels)
        before = report["native"]["irq_before"]
        for delta in (0, 1, 2):
            with self.subTest(delta=delta), patch.object(devonn, "verify_target"), \
                    patch.object(subprocess, "run") as invoke, \
                    patch.object(devonn, "irq_count", side_effect=[before, before+delta]), \
                    patch("fdvt_adapter.time.monotonic_ns", side_effect=[0, 100_000_000]):
                invoke.return_value.stdout = json.dumps(report).encode()
                if delta == 1:
                    self.assertEqual(run_adapter("offline", self.req, self.pixels), report)
                else:
                    with self.assertRaisesRegex(ValueError, "counter"):
                        run_adapter("offline", self.req, self.pixels)
                invoke.assert_called_once()

    def test_launcher_checks_observed_interrupts_and_cleans_up(self):
        binary = Path(__file__)
        directory = devonn.TEST_DIR + "/moltar.1234abcd"
        program = directory + "/client"
        sha = devonn.digest(binary.read_bytes())
        first = json.loads(self.header)["irq_before"]

        def interrupts(n):
            return f"120:   {n} 0 0 0 0 0 0 0 GICv3 213 Level aie\n".encode()

        for delta in (0, 1):
            replies = [directory.encode(), f"{sha}  {program}\n".encode(), interrupts(first),
                       self.raw, b"0\n", interrupts(first+delta), b""]
            with self.subTest(delta=delta), patch.object(devonn, "verify_target"), \
                    patch.object(devonn, "root", side_effect=replies) as transport, \
                    patch.object(devonn.time, "monotonic_ns", side_effect=[0, 100_000_000]):
                if delta:
                    self.assertEqual(devonn.run(binary, "convolution"), self.raw)
                else:
                    with self.assertRaisesRegex(ValueError, "counter"):
                        devonn.run(binary, "convolution")
                self.assertEqual(transport.call_args.args[0], f"rm -f {program}\nrmdir {directory}")

    def test_invalid_adapter_reports(self):
        original = self.replay(self.raw)
        for key, value in (("backend", "cpu"), ("result_job_id", "other"), ("status", "error")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_completion({**original, key: value}, self.req, devonn.SOURCE, pixels=self.pixels)
        for key, value in (("width", 15), ("height", 13), ("source", "cpu"), ("evidence", "")):
            bad = copy.deepcopy(original)
            bad["layer_output"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                conv.check_output(bad, self.req, self.expected)
        with self.assertRaises(ValueError):
            check_completion(original, self.req, "FDVT waitIrq", pixels=self.pixels)

    def test_refuse_before_transport(self):
        with patch.object(adapter, "run") as device:
            for key, value in (("kernel_sha256", "wrong"), ("divisor", 17), ("width", 15),
                               ("input_sha256", "other"), ("target_build", "other"), ("timeout_ms", 50)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    adapter.execute(None, {**self.req, key: value}, self.pixels)
            with self.assertRaises(ValueError):
                bank.run_bank(None, bank.pattern(), (17,) * 144)
            with self.assertRaises(ValueError):
                bank.run_bank(None, bytes([1])*10800, bank.default_weights())
            pixels, (mix, filters) = net.pattern(), net.default_weights()
            for args in ((pixels[1:], mix, filters), (b"\x80" + pixels[1:], mix, filters),
                         (pixels, (17,) + mix[1:], filters), (pixels, mix, (-17,) + filters[1:]),
                         (pixels, mix, (1,) * 1152), (pixels, mix, filters[:-1])):
                with self.assertRaises(ValueError):
                    net.run_network(None, *args)
            device.assert_not_called()

    def test_reject_inconsistent_network_maps(self):
        record = JOBS["network"]
        line, data = capture("network").split(b"\n", 1)
        for index in (-345600, -1):
            raw = bytearray(data)
            raw[index] ^= 1
            header = {**json.loads(line), "readback_sha256": devonn.digest(raw)}
            response = json.dumps(header).encode() + b"\n" + raw
            with patch.object(adapter, "run", return_value=response), patch.object(net.uuid, "uuid4") as rid:
                rid.return_value.hex = record["native"]["request_id"]
                with self.assertRaisesRegex(ValueError, "loop65|loop66"):
                    net.run_network(None, net.pattern(), *net.default_weights())

    def test_timeout_does_not_resubmit(self):
        with patch.object(adapter, "run", side_effect=subprocess.TimeoutExpired("test", 8)) as device:
            with self.assertRaises(subprocess.TimeoutExpired):
                adapter.execute(None, self.req, self.pixels)
            device.assert_called_once()


if __name__ == "__main__":
    unittest.main()
