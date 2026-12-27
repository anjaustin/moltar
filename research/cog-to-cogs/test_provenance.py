"""Check archived sources against their original, tracked receipts."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Provenance(unittest.TestCase):
    def check_files(self, base, entries):
        for path, digest in entries.items():
            with self.subTest(path=path):
                self.assertEqual(sha256((base / path).read_bytes()).hexdigest(), digest)

    def test_predictive_audit(self):
        for name in ("inputs.sha256", "audit.sha256"):
            lines = (HERE / "predictive_audit" / name).read_text().splitlines()
            self.check_files(ROOT, {path: h for h, path in (line.split("  ", 1) for line in lines)})

    def test_reader_diagnostic(self):
        base = HERE / "bsuite_redteam"
        for name in ("inputs", "confirmation", "stages", "reader_clock", "audit"):
            lines = (base / (name + ".sha256")).read_text().splitlines()
            self.check_files(base, {path: h for h, path in (line.split("  ", 1) for line in lines)})

    def test_direct_dialogue(self):
        direct = HERE / "integration/dialogue/direct"
        receipt = json.loads((direct / "verification.json").read_bytes())
        self.check_files(ROOT, receipt["sources"])
        self.check_files(direct, {"results.json": receipt["original"],
                                  "aligned-results.json": receipt["aligned"]})

    def test_lfm2(self):
        # The archive uses starred subscripts. Older hosts can still check
        # source bytes; CI also compiles them and recounts the observations.
        if sys.version_info >= (3, 11):
            subprocess.run([sys.executable, "-IBS", HERE / "lfm2/recount.py"], check=True)
        else:
            archive = HERE / "lfm2/archive"
            self.check_files(archive, json.loads((archive / "evidence.json").read_bytes())["sources"])
