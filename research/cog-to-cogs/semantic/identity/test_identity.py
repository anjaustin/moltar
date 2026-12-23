"""Small native checks, without a dataset, archive, phone or checkpoint."""
import json
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases as c

t = c.p.t
PLAY = "Play 09: Ivy Cole made a 28-yard field goal."
ECHO = f"{PLAY} {PLAY}"
FLAGS = ["CFLAGS=-Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all"]


def compile_tools(root, san=False):
    sp.run(["make","-s","-C",c.lock.S,"-f","Makefile","-f","checked.mk","-f","identity/identity.mk",
            f"OUT={root}",*(FLAGS if san else []),"identity"],check=True)


class Identity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        compile_tools(cls.root)

    def setUp(self):
        self.db = self.root/self._testMethodName

    def call(self,*req):
        data = sp.check_output([self.root/"linked",self.db],input=t.wire(*req))
        return list(map(json.loads,data.splitlines()))[1:]

    def test_link_and_revision(self):
        for i,(text,want) in enumerate([(ECHO,"1"),(ECHO.replace("28","29",1),None),
                                       (ECHO.replace("09","02",1),"2"),(ECHO,"1")]):
            self.call(t.put(text,base=i,op="game"))
            before = self.db.read_bytes()
            doc,a,m = self.call(t.inspect(),t.ask(c.COUNT,"a"))
            self.assertEqual(doc["revision"],i+1)
            self.assertEqual(a["answer"],want or c.p.DEFER)
            self.assertEqual(self.db.read_bytes(),before)
            if want:
                self.assertEqual(m["sources"],[["a",i+1,list(range(int(want)))]])
            else:
                self.assertTrue(doc["incomplete"])
                self.assertFalse(m["sources"])
        self.assertEqual(doc["facts"][0][5:],[ECHO.rindex("28"),2])

    def test_conflict(self):
        for i,tail in enumerate([PLAY.replace("Ivy","Eve"),PLAY.replace("Cole","Park"),
                                 PLAY.replace("made","missed"),PLAY.replace("09","9"),
                                 PLAY+" "+PLAY,PLAY+" It was void.",PLAY.replace("Play 09: ","")]):
            w,a,m = self.call(t.put(PLAY+" "+tail,base=i,op="game"),t.ask(c.COUNT,"a"))
            self.assertEqual((w["incomplete"],a["answer"],m["sources"]),(1,c.p.DEFER,[]))

    def test_corrupt_witness_and_versions(self):
        self.call(t.put(ECHO,op="game"))
        raw = self.db.read_bytes()
        # Supply a correct CRC despite each invalid corroborating span.
        for loc,n in ((0,2),(ECHO.index("28"),2),(ECHO.rindex("28"),1),
                      (ECHO.rindex("28")+1,2),(2**32-1,2),(1,2**32-1)):
            body = bytearray(raw[:-4])
            struct.pack_into("<2I",body,8+68+20,loc,n)
            self.db.write_bytes(body+struct.pack("<I",zlib.crc32(body)))
            self.reject("linked")
        self.db.write_bytes(raw)
        self.reject("semantic3")
        self.db.unlink()
        sp.check_output([self.root/"semantic3",self.db],input=t.wire(t.put(PLAY,op="game")))
        self.reject("linked")

    def reject(self,tool):
        before = self.db.read_bytes()
        proc = sp.run([self.root/tool,self.db],input=t.wire(t.inspect()),capture_output=True)
        self.assertEqual((proc.returncode,proc.stdout),(4,b""))
        self.assertEqual(before,self.db.read_bytes())

    def test_table_order(self):
        for i,n in enumerate((1,2,25,26,27,28)):
            row = c.table_example(n,True)
            self.call(t.put(row["text"],base=i,op="game"))
            d,a,m = self.call(t.inspect(),t.ask(c.COUNT,"a"))
            self.assertEqual(a["answer"],"2")
            self.assertEqual([(f[4],f[5]) for f in d["facts"]],row["witnesses"])
            self.assertEqual(m["sources"],[["a",i+1,[0,1]]])

    def test_conflicting_accounts(self):
        for i,kind in enumerate(("actor","period","value","status","missing","extra","swapped","ambiguous")):
            text = c.table_example(1,True,kind)["text"]
            self.assertEqual(self.call(t.put(text,base=i,op="game"))[0]["incomplete"],1)

    def test_single_digit_and_capacity(self):
        single = ECHO.replace("28","7")
        w,d = self.call(t.put(single,op="game"),t.inspect())
        self.assertEqual((w["facts"],d["facts"][0][5:]),(1,[single.rindex("7"),1]))
        full = " ".join(PLAY.replace("09",f"{i:02}") for i in range(64))
        self.assertEqual(self.call(t.put(full,base=1,op="game"))[0]["facts"],64)
        self.assertTrue(self.call(t.put(full+" "+PLAY,base=2,op="game"))[0]["incomplete"])

    def test_same_facts_are_insufficient(self):
        for family in ("id","relation","ruling"):
            a,b = list(c.collisions(family))[:2]
            self.assertEqual(len(a["text"]),len(b["text"]))
            self.assertNotEqual(c.rerun.audit.v.value(a["events"],"count"),
                                c.rerun.audit.v.value(b["events"],"count"))
            rows = []
            for side,row in enumerate((a,b)):
                data = sp.check_output([self.root/"semantic3",str(self.db)+family+str(side)],
                    input=t.wire(t.put(row["text"],op="game"),t.inspect()))
                doc = json.loads(data.splitlines()[-1])
                doc.pop("source")
                rows.append(doc)
            self.assertEqual(*rows)


if __name__=="__main__":
    unittest.main()
