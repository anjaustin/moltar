"""Offline tests, including a fresh isolated replay with no build/ inputs."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE/"order")]
import ordered
import trials
from speaker import Speaker
from audit import Reference
from recount import recount


def load(name):
    return json.loads((HERE/name).read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


class TestLanguage(unittest.TestCase):
    def test_receipts(self):
        original, follow = load("results.json"), load("order/results.json")
        self.assertEqual(original["lock"], digest(HERE/"lock.json"))
        self.assertEqual(follow["lock"], digest(HERE/"order/lock.json"))
        self.assertEqual(original["ledger"]["events"], follow["recount"]["events"])
        for name, version in (("py312.json", "3.12.15"), ("py39.json", "3.9.6")):
            first, second = load(name), load("order/"+name)
            self.assertEqual(first["python"], version)
            self.assertEqual(second["version"], version)
            self.assertEqual(first["binary"], load("lock.json")["python"][version])
            self.assertFalse(first["portable"])
            self.assertEqual(first["cases"], original["ledger"]["sha256"])
            self.assertEqual(first["outputs"], {f:digest(HERE/f) for f in ("results.json", "english.jsonl")})
            self.assertEqual(second["exit"], 0)
            self.assertEqual(second["sha256"], digest(HERE/"order/results.json"))
            self.assertGreater(first["elapsed_ns"], sum(first["stage_ns"].values()))

    def test_gap_memory_exchange(self):
        for invert in (0, 1):
            rows = list(trials.gap(invert))
            data = [(stem+b" sometimes "+verb, 0) for _, stem, verb in rows]
            auto = Speaker(data, 0, "learn")
            self.assertEqual(auto.codec.delimiter, b"l")
            m = Speaker(data, 0, "space", 32)
            for i, (_, stem, verb) in enumerate(rows):
                prompt = stem+b" sometimes"*1024
                self.assertEqual(m.free(prompt, "direct", None)[:2], (prompt+b" "+verb, "end"))
                donor = rows[1-i]
                state = m.start(donor[1]+b" sometimes")
                self.assertEqual(m.free(prompt, "direct", None, state[1])[:2],
                                 (prompt+b" "+donor[2], "end"))

    def test_transfer_and_mutated_link(self):
        data = [(s, 0) for s in trials.agreement(0)]
        m = Speaker(data, 0, "learn")
        prompt = b"the guards near the lamp usually"
        result = m.free(prompt, "transfer", None)
        self.assertEqual(result[:2], (prompt+b" sing softly", "end"))
        self.assertEqual(result[2][0][1], "transfer")
        row = m.rows[m.address[b"usually"]]
        row.transfer[m.address[b"sing"]] ^= 1 << m.address[b"guards"]
        with self.assertRaises(AssertionError):
            Reference(m, data, 0, "learn", None)

    def test_order_and_competing_lessons(self):
        m = Speaker([(s, 0) for s in trials.agreement(0)], 0, "learn")
        a = b"the pilot near the doctors usually"
        b = b"the doctors near the pilot usually"
        self.assertEqual(m.start(a), m.start(b))
        agent = ordered.Order(m)
        agent.start(False)
        for p in (a, b):
            self.assertEqual(m.free(p, "transfer", None)[1], "conflict")
            self.assertEqual(agent.generate(p, False)[0], "conflict")
        agent.teach(b"the guard near the farmers often walks home")
        first = agent.generate(a, False)
        second = agent.generate(b, False)
        self.assertEqual(first, ("end", [b"sings", b"softly"]))
        self.assertEqual(second, ("end", [b"sing", b"softly"]))
        self.assertEqual(agent.generate(a, True), second)
        agent.teach(b"the guard near the farmers often walk home")
        self.assertEqual(agent.generate(b, False)[0], "conflict")

    def test_order_controls_one_by_one(self):
        for invert, reversed_examples in product((0, 1), (False, True)):
            records = trials.agreement(invert)
            if reversed_examples:
                records.reverse()
            m = Speaker([(s, 0) for s in records], 0, "learn")
            agent = ordered.Order(m)
            agent.start(False)
            for s in records:
                agent.teach(s)
            self.assertEqual(agent.witnesses, [])
            agent.teach(trials.sentence(4, 0, "farmer", 1, 0, 1, invert)[1])
            for kind, _, pair in trials.agreement_probes(invert):
                for prompt, expected, _ in pair:
                    status, words = agent.generate(prompt, False)
                    self.assertEqual(status, "end")
                    full = b" ".join([prompt]+words)
                    if kind == "roles":
                        self.assertEqual(full, expected)
                    else:
                        self.assertEqual((full, status), m.free(prompt, "transfer", None)[:2])

    def test_room_without_text_prompt(self):
        for order, expected in (("separated", 100), ("reordered", 100), ("adjacent", 0), ("shared", 0)):
            lessons, ports, receiver = trials.room(order, "primary")
            m = Speaker(lessons, ports, "learn")
            success = 0
            for i, j, b in trials.goals(False):
                request = trials.encode("primary", (i, j, b))
                calls = []
                def sensor(port):
                    calls.append(port)
                    return request >> port & 1
                full, status, steps, cycle = m.free(b"", "transfer", sensor)
                self.assertEqual(len(calls), len(set(calls)))
                if order == "shared":
                    self.assertEqual(status, "cycle")
                    self.assertLess(cycle, len(steps))
                    continue
                self.assertEqual(status, "end")
                goal = receiver[full]
                self.assertEqual(full in {s for s, _ in lessons}, order == "adjacent")
                success += goal == (i, j, b)
            self.assertEqual(success, expected)

    def test_all_english_attempts(self):
        rows = [json.loads(s) for s in (HERE/"english.jsonl").read_bytes().splitlines()]
        ids = {(r["fold"], r["file"], r["paragraph"], r["mode"], r["arm"]) for r in rows}
        self.assertEqual(len(rows), len(ids))
        self.assertEqual(len(rows), 720)
        self.assertEqual(Counter(r["status"] for r in rows), {"cycle":612, "missing":108})
        self.assertFalse(any(r["correct"] for r in rows))
        for row in rows:
            if row["status"] == "cycle":
                self.assertTrue(0 <= row["cycle_start"] < row["steps"])
            else:
                self.assertIsNone(row["cycle_start"])
        files = load("order/results.json")["recount"]["english"]["files"]
        self.assertEqual(sum(files[k] for k in
                             ("unseen_target", "unseen_predecessor", "absent_transition", "reachable")),
                         files["steps"])
        self.assertEqual(files["last_hits"]+files["gained"]-files["lost"], files["hits"])

    def test_fail_closed(self):
        with TemporaryDirectory() as name:
            target = Path(name)/"cases.jsonl"
            target.write_bytes(b"")
            with self.assertRaises(AssertionError):
                recount(target, load("results.json"))
            for path in (HERE/"run.py", HERE/"order/probe.py"):
                proc = subprocess.run([sys.executable, "-IBSO", path, target], capture_output=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(b"-IBS", proc.stderr)

    def test_fresh_copy(self):
        with TemporaryDirectory() as name:
            top = Path(name)
            work = top/HERE.relative_to(ROOT)
            inputs = load("lock.json")
            for rel in inputs["inputs"]:
                (top/rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/rel, top/rel)
            extra = ["order/"+n for n in load("order/lock.json") if not n.startswith("../")]
            for rel in ("lock.json", "results.json", "order/lock.json", *extra):
                (work/rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(HERE/rel, work/rel)
            out = top/"record"
            opts = [] if digest(Path(sys.executable)) in inputs["python"].values() else ["--portable"]
            subprocess.run([sys.executable, "-IBS", work/"run.py", *opts, out],
                           check=True, cwd=top, stdout=subprocess.DEVNULL)
            for file in ("results.json", "english.jsonl"):
                self.assertEqual(digest(out/file), digest(HERE/file))
            data = subprocess.check_output([sys.executable, "-IBS", work/"order/probe.py",
                                            *opts, out/"cases.jsonl"], cwd=top)
            self.assertEqual(sha256(data).hexdigest(), digest(HERE/"order/results.json"))
            (work/"gates.py").write_bytes(b"")
            fail = subprocess.run([sys.executable, "-IBS", work/"run.py", *opts, top/"other"],
                                  capture_output=True, cwd=top)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn(b"Changed input", fail.stderr)


if __name__ == "__main__":
    unittest.main()
