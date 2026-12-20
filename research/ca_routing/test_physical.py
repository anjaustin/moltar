"""Offline capture tests and negative controls. No ADB calls."""

import json
import lzma
import unittest
from copy import deepcopy

import gpu
import native
import physical_audit as audit


def capture(name):
    raw = lzma.decompress((native.DATA / (name+".xz")).read_bytes())
    meta, native_response = raw.split(b"\n", 1)
    return json.loads(meta), native_response


class PhysicalTests(unittest.TestCase):
    def test_one_job_footprint(self):
        # The only difference is two cells west of the detector. All 16
        # measured-model outputs there agree at t=1; occupancy differs at t=2.
        n = native.net.N
        values = []
        for p in (0, 1):
            x = bytearray(2*n)
            x[0] = p
            x[n:n+3] = b"\x01"*3
            maps = []
            for _ in range(2):
                first = native.net.reference(x, native.MIX, native.FILTERS)["loop66"]
                maps.append(first[32:48])
                x = first[::16]+first[1::16]
            values.append(maps)
        self.assertEqual(values[0][0], values[1][0])
        self.assertEqual((values[0][1][0], values[1][1][0]), (0, 1))

    def test_synthetic_captures(self):
        self.assertEqual(audit.archive(), 30)
        aie = audit.aie()
        self.assertEqual((aie["site_updates"], aie["contexts"], aie["gate_answers"], aie["cut"]),
                         (216000, 64, 64, 258))
        self.assertEqual((aie["unseen"], aie["writes"], aie["frozen_bit_ticks"]), (64, 128, 1344))
        feedback = audit.feedback()
        self.assertEqual([feedback[k]["wrong_issued"] for k in ("live", "no-return", "no-error")],
                         [0, 336, 399])
        self.assertEqual(feedback["live"]["locked_ticks"], 47556)
        counts = audit.parity()
        self.assertEqual((counts["unseen"], counts["forced"], counts["forced_errors"]), (14400, 9024, 0))
        self.assertEqual((counts["lower_bound"], counts["errors"], counts["cut_forced_errors"]),
                         (2688, 2688, 2712))
        self.assertEqual((counts["writes"], counts["frozen_bit_ticks"]), (2304, 565248))

    def test_trace_controls(self):
        meta, response = capture("tick-10")
        job = json.loads(response.partition(b"\n")[0])
        events = meta["events"]
        native.check_trace(events, job)
        i, j = (next(k for k, row in enumerate(events) if row[3] == msg) for msg in native.IRQ)
        self.assertEqual(events[j][0]-events[j-1][0], 2)
        self.assertEqual([row[3] for row in events[i+1:j]], ["in", "sys_exit 29 0"])
        for fault in ("sleep", "cpu", "dup", "late", "entry", "exit"):
            bad = deepcopy(events)
            if fault == "sleep":
                bad[i-1][3] = "out S"
            elif fault == "cpu":
                bad[j][1] = 7
            elif fault == "dup":
                bad.insert(i, bad[i])
            elif fault == "late":
                bad[i][1:], bad[i+1][1:] = bad[i+1][1:], bad[i][1:]
            else:
                bad.pop(i if fault == "entry" else j)
            with self.assertRaises(ValueError, msg=fault):
                native.check_trace(bad, job)

    def test_readback_used_and_enforced(self):
        meta, response = capture("tick-00")
        row = json.loads((native.DATA / "predictions.json").read_bytes())["frames"]["tick-00"]
        chain = native.Chain()
        before = chain.inputs("tick-00")
        native.validate(meta, response, "tick-00", row, chain)
        baseline = chain.inputs("tick-01")
        raw = response[-172800:]
        for channel in (0, 1):
            # An intervention on a raw returned bit changes that same plane
            # of the next input. The frozen wire digest must then fail.
            fake = bytearray(raw)
            fake[channel] ^= 1
            changed = native.Chain()
            changed.accept("tick-00", before, fake)
            nxt = changed.inputs("tick-01")
            self.assertEqual([i for i, (a, b) in enumerate(zip(baseline, nxt)) if a != b], [10800*channel])
            bad = response[:-172800]+fake
            with self.assertRaises(ValueError):
                native.validate({**meta, "capture": native.sha(bad)}, bad, "tick-00", row, native.Chain())
        with self.assertRaises(ValueError):
            native.validate(meta, response, "tick-00", {**row, "kernel": "0"*64}, native.Chain())

    def test_gpu_evidence(self):
        for folder, name, digest in ((native.DATA, "gpu-confirm.xz", gpu.PLAN),
                                     (native.DATA / "parity", "gpu.xz", gpu.PARITY_PLAN)):
            raw = lzma.decompress((folder / name).read_bytes())
            trace = json.loads((folder / "gpu-trace.json").read_bytes())
            plan = (folder / "gpu.json").read_bytes()
            self.assertEqual(native.sha(plan), digest)
            self.assertEqual(native.sha(raw.partition(b"\n")[2]), json.loads(plan)["trace"])
            gpu.check_trace(trace, raw, digest)
            with self.assertRaises(ValueError):
                gpu.check_trace(trace, raw[:-1], digest)
            trace["events"] = [e for e in trace["events"] if "irq_handler_entry" not in e[-1]]
            with self.assertRaises(ValueError):
                gpu.check_trace(trace, raw, digest)


if __name__ == "__main__":
    unittest.main()
