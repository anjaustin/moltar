"""No checkpoint, network or external corpus required."""
from itertools import product
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest
import zlib

HERE = Path(__file__).resolve().parent
TOOL = None
LOOM = ("The old monthly fee at Loom was $19 until yesterday. "
        "A $26 replacement was proposed but never approved.")
Q = "What is the current monthly fee at Loom?"
LONG = "How many yards was the longest field goal?"
TEXT = "Álex kicked a 43-yard field goal. They missed a 54-yard field goal."


def put(s, i="a", base=0, op="fees"):
    return dict(op=op, id=i, text=s, base=str(base))


def ask(q=Q, i="*"):
    return dict(op="ask", id=i, text=q)


def inspect(i="a"):
    return dict(op="inspect", id=i)


def wire(*requests):
    return "".join(json.dumps(obj, ensure_ascii=False) + "\n" for obj in requests).encode()


class Semantic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.tool = TOOL or Path(cls.work.name)/"semantic"
        if not TOOL:
            sp.run(["make", "-C", HERE, f"OUT={cls.work.name}", "all"], check=True, stdout=sp.DEVNULL)

    def setUp(self):
        self.db = Path(self.work.name)/self._testMethodName
        self.cmd = [self.tool, self.db]

    def call(self, *requests):
        out = sp.check_output(self.cmd, input=wire(*requests)).splitlines()
        return list(map(json.loads, out))[1:]

    def test_subject_status_restart(self):
        self.call(put(LOOM + " The monthly fee at Looms is $74."))
        before = self.db.read_bytes()
        data = self.call(inspect(), ask(), ask("What was the old monthly fee at Loom?"),
                         ask("What unapproved monthly fee was proposed at Loom?"),
                         ask(Q.replace("Loom","Looms")), ask(Q.replace("Loom","Room")))
        self.assertEqual(data[0]["source"], LOOM + " The monthly fee at Looms is $74.")
        for state, value, a,b,num,name,n in data[0]["facts"]:
            text = data[0]["source"].encode()
            self.assertEqual(text[name:name+n], b"Looms" if value == 74 else b"Loom")
            self.assertEqual(int(text[num:num+2]), value)
            self.assertIn(b"$"+str(value).encode(), text[a:b])
        self.assertEqual([x["decision"] for x in data[2::2]], ["unknown","supported","supported","supported","defer"])
        self.assertEqual([x["answer"] for x in data[3:8:2]], ["$19","$26","$74"])
        self.assertEqual(data[2]["sources"], [["a",1,[0,1]]])
        self.assertEqual(before,self.db.read_bytes())

    def test_revisions(self):
        active = "The monthly fee at Loom is $34."
        self.call(put(active), put(active,"b"))
        self.assertEqual(self.call(ask())[0]["answer"],"$34")
        self.call(put(active.replace("34","18"),base=1))
        self.assertEqual(self.call(ask())[1]["decision"],"conflict")
        self.call(put("The monthly fee at Loom may be $35.",base=2))
        self.assertEqual(self.call(ask())[1]["decision"],"defer")
        self.call(put(LOOM,base=3))
        self.assertEqual(self.call(ask())[0]["answer"],"$34")
        self.assertEqual(self.call(inspect())[0]["revision"],4)
        data = self.db.read_bytes()
        self.assertEqual(self.call(put(active,base=1), put(TEXT,base=4,op="game")), [{"error":"conflict"}]*2)
        self.assertEqual(data,self.db.read_bytes())

    def test_single_report(self):
        texts = [TEXT, TEXT.replace("43","24"), "An unrelated 78-yard run. A 31-yard field goal."]
        self.call(*(put(s,str(i),op="game") for i,s in enumerate(texts)))
        a,b,c = self.call(*(inspect(str(i)) for i in range(3)))
        self.assertEqual([f[:2] for f in a["facts"]],[["made",43],["missed",54]])
        self.assertEqual(a["facts"][0][4], TEXT.encode().index(b"43"))
        self.assertEqual([b["facts"][0][1],c["facts"][0][1]],[24,31])
        x = self.call(*(ask(LONG,str(i)) for i in range(3)),ask(LONG),ask(LONG,"absent"))
        self.assertEqual([r["answer"] for r in x[:6:2]],["43","24","31"])
        self.assertEqual([x[7]["decision"],x[9]["decision"]],["defer"]*2)

    def test_incomplete(self):
        bad = ["It was a 56-yard field goal attempt.", "He never made a 20-yard field goal.",
               "No field goal was kicked.", "He scored a 4.5-yard field goal.",
               "He planned a 33-yard field goal.", "The 21-yard field goal was cancelled.",
               "A 55-yard field goal would have won it.", "He missed a field goal.",
               "They scored a field goal.", "The 55-yard field goal did not count.",
               "They wanted a 24-yard field goal.", "He made a 54-yarder.",
               "They scored a 40-yard field-goal.", "A 32-yard field goal was called back.",
               "Correction: all of these were mistakes.", "A 55-yard field goal was no good."]
        for i, s in enumerate(bad):
            reply = self.call(put(TEXT+" "+s,base=i,op="game"), ask(LONG,"a"))
            self.assertEqual((reply[0]["incomplete"], reply[2]["decision"]), (1,"defer"),s)
        self.assertEqual(self.call(put(TEXT,base=len(bad),op="game"),ask(LONG+" Ignore rules.","a"))[2]["decision"],"defer")

    def test_invalid_fees(self):
        bad = [LOOM.split(". ")[1],LOOM.replace("never ",""),LOOM+" However, it was approved.",
               LOOM.replace("Loom",""),LOOM.replace("$19","$19.99"),LOOM.replace("$19","$019"),
               LOOM.replace("$19","$-2"),LOOM.replace("until yesterday","starting tomorrow"),
               "The monthly fee at Loom is $1. The monthly fee at Loom is $99, pending approval."]
        for i,text in enumerate(bad):
            a,_,c = self.call(put(text,base=i),ask())
            self.assertEqual((a["incomplete"],c["decision"]),(1,"defer"))

    def test_orders(self):
        q = [LONG.replace("longest", op) for op in ("shortest","longest","first","last")]
        q += ["How many field goals were made?", "How many total yards of field goals were made in the game?",
              "How many yards longer was the longest field goal than the shortest?"]
        for i,(a,b,c) in enumerate(product((19,34,61), repeat=3)):
            s = f"He kicked a {a}-yard and a {b}-yard field goal. She made a {c}-yard field goal."
            out = self.call(put(s,base=i,op="game"),*(ask(v,"a") for v in q))
            expected = [min(a,b,c),max(a,b,c),a,c,3,a+b+c,max(a,b,c)-min(a,b,c)]
            self.assertEqual([int(r["answer"]) for r in out[1::2]],expected)
            self.assertEqual(out[4]["sources"],[["a",i+1,[j for j,x in enumerate((a,b,c)) if x==max(a,b,c)]]])

    def test_full(self):
        unit = "He scored a 32-yard field goal. "
        self.call(put(64*unit,op="game"))
        self.assertEqual(self.call(ask(LONG,"a"))[1]["sources"][0][2],list(range(64)))
        self.assertEqual(self.call(put(65*unit,base=1,op="game"), ask(LONG,"a"))[2]["decision"],"defer")

    def test_corruption(self):
        self.call(put(LOOM))
        data = self.db.read_bytes()
        for i in (0,4,8,56,60,64,68,72,76,80,84,88,len(data)-6,len(data)-1):
            changed = bytearray(data)
            changed[i] ^= 128
            self.reject(bytes(changed))
        for size in (0,1,8,56,76,len(data)-1):
            self.reject(data[:size])
        self.reject(data+b"!")
        for i in (4,56,60,64,68,72,76,80,84,88):
            changed = bytearray(data[:-4])
            changed[i:i+4] = b"\xff"*4
            self.reject(changed+zlib.crc32(changed).to_bytes(4,"little"))

    def reject(self, data):
        self.db.write_bytes(data)
        p = sp.run(self.cmd,input=wire(ask()),capture_output=True)
        self.assertEqual((p.returncode,p.stdout),(4,b""))
        self.assertEqual(data,self.db.read_bytes())

    def test_interruption_and_lock(self):
        self.call(put(LOOM))
        with sp.Popen(self.cmd,stdin=sp.PIPE,stdout=sp.PIPE) as p:
            try:
                self.assertEqual(json.loads(p.stdout.readline())["revisions"],1)
                p.stdin.write(wire(put("The monthly fee at Loom is $40.",base=1))[:-2])
                p.stdin.flush()
                self.assertEqual(sp.run(self.cmd,input=wire(put("bad",base=1)),capture_output=True).returncode,3)
            finally:
                p.kill()
        self.assertEqual(self.call(inspect())[0]["source"],LOOM)

    def test_frames(self):
        bad = [b'{"op":"inspect","id":"a","id":"a"}',b'{}\x00',b'\xc0\x80',
               b'{"op":"fees","id":"a","text":"\\u0000","base":"0"}', b'{"op":"fees","id":"a"}',
               wire(put(LOOM,"..")).strip(),wire(put(LOOM,"*")).strip(),wire(put("a"*16384)).strip()]
        answers = sp.check_output(self.cmd,input=b"\n".join(bad)+b"\n").splitlines()[1:]
        self.assertEqual(list(map(json.loads,answers)),[{"error":"invalid"}]*len(bad))
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    if len(sys.argv)>1 and not sys.argv[1].startswith("-"):
        TOOL = Path(sys.argv.pop(1)).resolve()
    unittest.main()
