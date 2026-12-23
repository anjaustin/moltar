"""Offline tamper and scope checks, using private copies only."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import audit as a
import rerun


class Recount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records,cls.stats=a.compact()

    def test_new_and_repeated(self):
        expected=[(84,42,0),(72,36,4),(88,44,0),(85,42,1),(86,43,0),(84,42,2)]
        for i,values in enumerate(expected):
            n=i//2+1
            name=f"panel{n}{'AB'[i%2]}"
            z=self.stats["primary"][name+f"_v{n}"]
            self.assertEqual((z["right"],z["pair"],z["unsupported"]),values)
            if n!=3:
                self.assertEqual(self.stats["primary"][name+"_v3"]["right"],100)

    def test_malformed_records(self):
        cases=[
            lambda rec:rec.pop(),
            lambda rec:rec[0].update(i=7),
            lambda rec:rec[0].update(panel=3),
            lambda rec:rec[0]["readers"][0].update(answer="100"),
            lambda rec:rec[0]["readers"][0].update(citations=[]),
            lambda rec:rec[0]["readers"][0].update(incomplete=1),
            lambda rec:rec[0]["readers"][0].update(supported=False),
            lambda rec:rec[0]["readers"][0]["observed"].clear(),
            lambda rec:rec[1].update(report="different"),
            lambda rec:rec[1].update(source=rec[0]["source"]),
            lambda rec:rec[401].update(events=rec[400]["events"]),
            lambda rec:rec[400]["events"].reverse(),
            lambda rec:rec[0]["drafts"].pop(),
            lambda rec:rec[0].update(op="unsupported"),
        ]
        for i,mutate in enumerate(cases):
            with self.subTest(i=i):
                records=copy.deepcopy(self.records)
                mutate(records)
                with self.assertRaises((AssertionError,ValueError)):
                    a.tally(records)

    def test_pinned_exports(self):
        with tempfile.TemporaryDirectory() as work:
            d=Path(work)
            for name in a.COMPACT:
                (d/name).write_bytes((HERE/name).read_bytes())
            a.compact(d)
            for name in a.COMPACT:
                raw=(d/name).read_bytes()
                (d/name).write_bytes(raw+b"\n")
                with self.assertRaises(AssertionError):
                    a.compact(d)
                (d/name).write_bytes(raw)

    def test_citations_and_outcome(self):
        repeated=self.records[512]
        self.assertEqual(repeated["readers"][0]["answer"],"40")
        self.assertEqual(len(repeated["readers"][0]["citations"]),2)
        self.assertFalse(repeated["readers"][0]["supported"])
        self.assertTrue(a.h.prose("The shortest field goal was 23 yards.","min",23))
        for reply in ("The longest field goal was 23 yards.","23 yards\n\nUNKNOWN","123","23 23"):
            self.assertFalse(a.h.prose(reply,"min",23))

    def test_failed_attempt_changes_target(self):
        events=[(0,-60),(1,45),(2,44)]
        self.assertEqual(a.v.value(events,"max"),45)
        self.assertEqual(a.v.value([(0,60),*events[1:]],"max"),60)

    def test_distinct_positions(self):
        z=a.events(self.records)["panel3_v3"]
        self.assertEqual((z["expected"],z["recovered"],z["missing"],z["spurious"]),(714,644,70,8))
        self.assertEqual((z["usable_exact"],z["marked_incomplete"]),(170,28))

    def test_reproduction_fingerprint(self):
        row=dict(start={"revisions":0},end={"revisions":1},digest="snapshot",size=123,
                 loaded=[{"id":"a","source":"text","revision":1}],
                 writes=[{"revision":1,"read_ns":12}],
                 replies={"primary":[{"answer":"32","sources":[["a",1,[0]]],"peak_bytes":8}]})
        expected=rerun.observation(row)
        row["writes"][0]["read_ns"]=90
        row["replies"]["primary"][0]["peak_bytes"]=12
        self.assertEqual(rerun.observation(row),expected)
        for edit in (lambda x:x.update(digest="changed"),
                     lambda x:x["end"].update(revisions=2),
                     lambda x:x["loaded"][0].update(source="other"),
                     lambda x:x["replies"]["primary"][0].update(answer="31"),
                     lambda x:x["replies"]["primary"][0].update(sources=[["a",1,[1]]])):
            changed=copy.deepcopy(row)
            edit(changed)
            self.assertNotEqual(rerun.observation(changed),expected)


if __name__=="__main__":
    unittest.main()
